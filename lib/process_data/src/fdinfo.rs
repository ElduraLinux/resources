use std::collections::{BTreeMap, HashMap};
use std::ffi::CStr;
use std::mem::MaybeUninit;
use std::ops::ControlFlow;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::str::FromStr;

use log::trace;

use crate::gpu_usage::{
    EngineCycles, EngineNs, GpuClientId, GpuClientSnapshots, GpuDriverStats, GpuIdentifier,
};
use crate::npu_usage::NpuUsageStats;
use crate::pci_slot::PciSlot;

/// Character device majors used by DRM (`/dev/dri`) and accel (`/dev/accel`).
const DRM_CHAR_MAJOR: u32 = 226;
const ACCEL_CHAR_MAJOR: u32 = 261;

/// Buffer size for `getdents64` directory reads on `/proc/<pid>/fd`.
const DIRENT_BUF_SIZE: usize = 4096;
/// Prefix buffer for `readlinkat` on `/proc/<pid>/fd/<n>`.
const LINK_BUF_SIZE: usize = 256;
/// Typical kernel `fdinfo` files are a few hundred bytes to ~2 KiB.
const FDINFO_STACK_BUF_SIZE: usize = 4096;
/// Upper bound when falling back to heap allocation for unusually large `fdinfo` files.
const FDINFO_MAX_SIZE: usize = 256 * 1024;

#[derive(Debug, Default)]
pub struct DrmUsageStats {
    pub gpu: BTreeMap<GpuIdentifier, GpuClientSnapshots>,
    pub npu: BTreeMap<PciSlot, NpuUsageStats>,
}

/// Reusable scratch buffers shared across processes during one `/proc` scan so that
/// non-DRM processes allocate nothing on the heap and do not re-initialize large stack
/// buffers on every process.
pub struct FdinfoScratch {
    dirent_buf: [u8; DIRENT_BUF_SIZE],
    link_buf: [u8; LINK_BUF_SIZE],
    stack_buf: [u8; FDINFO_STACK_BUF_SIZE],
    overflow_buf: Vec<u8>,
    rdev_gpu_cache: HashMap<(u32, u32), GpuIdentifier>,
}

impl Default for FdinfoScratch {
    fn default() -> Self {
        Self {
            dirent_buf: [0u8; DIRENT_BUF_SIZE],
            link_buf: [0u8; LINK_BUF_SIZE],
            stack_buf: [0u8; FDINFO_STACK_BUF_SIZE],
            overflow_buf: Vec::new(),
            rdev_gpu_cache: HashMap::new(),
        }
    }
}

#[inline]
fn retry_eintr(mut op: impl FnMut() -> libc::c_int) -> libc::c_int {
    loop {
        let ret = op();
        if ret < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return ret;
    }
}

#[inline]
fn retry_eintr_isize(mut op: impl FnMut() -> isize) -> isize {
    loop {
        let ret = op();
        if ret < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        return ret;
    }
}

fn open_dir_cstr(path: &CStr) -> Option<OwnedFd> {
    let fd = retry_eintr(|| {
        // SAFETY: `path` is a NUL-terminated C string.
        unsafe {
            libc::open(
                path.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        }
    });
    if fd < 0 {
        None
    } else {
        // SAFETY: `fd` is a newly opened, valid file descriptor.
        Some(unsafe { OwnedFd::from_raw_fd(fd) })
    }
}

#[cfg(test)]
fn open_dir_at(dir_fd: RawFd, name: &CStr) -> Option<OwnedFd> {
    let fd = retry_eintr(|| {
        // SAFETY: `dir_fd` is an open directory FD and `name` is a NUL-terminated C string.
        unsafe {
            libc::openat(
                dir_fd,
                name.as_ptr(),
                libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC,
            )
        }
    });
    if fd < 0 {
        None
    } else {
        // SAFETY: `fd` is a newly opened, valid file descriptor.
        Some(unsafe { OwnedFd::from_raw_fd(fd) })
    }
}

/// Iterate entries of an open directory FD via `getdents64` using a caller-provided
/// buffer, avoiding glibc `fdopendir`'s 32 KiB per-process heap allocation.
fn for_each_dir_entry(
    dir_fd: RawFd,
    buf: &mut [u8; DIRENT_BUF_SIZE],
    mut f: impl FnMut(&CStr) -> ControlFlow<()>,
) {
    loop {
        let n = loop {
            // SAFETY: `dir_fd` is a valid open directory FD and `buf` is valid writable memory.
            let ret =
                unsafe { libc::syscall(libc::SYS_getdents64, dir_fd, buf.as_mut_ptr(), buf.len()) };
            if ret < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            break ret;
        };
        if n <= 0 {
            break;
        }
        let n = n as usize;
        let mut offset = 0usize;
        // Linux `struct linux_dirent64` layout:
        // d_ino (u64, 0..8), d_off (i64, 8..16), d_reclen (u16, 16..18), d_type (u8, 18), d_name (19..)
        while offset + 19 < n {
            let reclen = u16::from_ne_bytes([buf[offset + 16], buf[offset + 17]]) as usize;
            if reclen < 20 || offset + reclen > n {
                break;
            }
            let name_region = &buf[offset + 19..offset + reclen];
            if let Ok(name) = CStr::from_bytes_until_nul(name_region)
                && f(name).is_break()
            {
                return;
            }
            offset += reclen;
        }
    }
}

/// Whether `mode` and device `major` describe a DRM or accel character device.
#[inline]
#[must_use]
fn is_drm_device(mode: u32, major: u32) -> bool {
    (mode & libc::S_IFMT) == libc::S_IFCHR && matches!(major, DRM_CHAR_MAJOR | ACCEL_CHAR_MAJOR)
}

/// Filter `/proc/<pid>/fd/<n>` symlink targets purely in memory before touching `fstatat`.
///
/// `readlinkat` on `/proc/<pid>/fd/<n>` resolves `d_path` strictly from kernel dcache
/// without invoking the target filesystem's `->getattr()`. Restricting `fstatat` to
/// `/dev/...` candidates prevents hangs on disconnected FUSE (`gvfsd-fuse`, `sshfs`),
/// 9p, or NFS mounts and skips sockets, pipes, anon_inodes, regular files, and common
/// non-DRM devices in a single syscall. Because `libdrm` and standard Linux container
/// runtimes expose DRM and accel device nodes under `/dev/...`, non-`/dev/` targets
/// (such as private `mknod` nodes outside `/dev`) are intentionally skipped rather than
/// falling back to opening `/proc/<pid>/fdinfo/<fd>` on every regular file FD each tick.
#[inline]
#[must_use]
fn should_stat_fd_target(target: &[u8]) -> bool {
    if !target.starts_with(b"/dev/") {
        return false;
    }
    if target.starts_with(b"/dev/shm/") || target.starts_with(b"/dev/pts/") {
        return false;
    }
    !matches!(
        target,
        b"/dev/null"
            | b"/dev/zero"
            | b"/dev/full"
            | b"/dev/urandom"
            | b"/dev/random"
            | b"/dev/tty"
            | b"/dev/ptmx"
    )
}

/// Classify an open FD entry relative to `/proc/<pid>/fd` without heap allocation,
/// returning `(rdev_major, rdev_minor)` for DRM/accel character devices.
fn classify_drm_fd(
    fd_dir_fd: RawFd,
    name: &CStr,
    link_buf: &mut [u8; LINK_BUF_SIZE],
) -> Option<(u32, u32)> {
    let link_len = retry_eintr_isize(|| {
        // SAFETY: `fd_dir_fd` is an open directory FD, `name` is NUL-terminated,
        // and `link_buf` is valid writable memory.
        unsafe {
            libc::readlinkat(
                fd_dir_fd,
                name.as_ptr(),
                link_buf.as_mut_ptr().cast::<libc::c_char>(),
                link_buf.len(),
            )
        }
    });
    if link_len <= 0 {
        return None;
    }
    let target = &link_buf[..link_len as usize];
    if !should_stat_fd_target(target) {
        return None;
    }

    let mut st: MaybeUninit<libc::stat> = MaybeUninit::uninit();
    let ret = retry_eintr(|| {
        // SAFETY: `fd_dir_fd` is an open directory FD, `name` is NUL-terminated,
        // and `st` points to writable `libc::stat` storage.
        unsafe { libc::fstatat(fd_dir_fd, name.as_ptr(), st.as_mut_ptr(), 0) }
    });
    if ret != 0 {
        return None;
    }

    // SAFETY: `fstatat` succeeded and initialized `st`.
    let st = unsafe { st.assume_init() };
    #[allow(clippy::unnecessary_cast)]
    let rdev = st.st_rdev as libc::dev_t;
    let major = libc::major(rdev);
    let minor = libc::minor(rdev);
    #[allow(clippy::unnecessary_cast)]
    let mode = st.st_mode as u32;
    is_drm_device(mode, major).then_some((major, minor))
}

fn parse_card_enumerator(name: &str) -> Option<usize> {
    name.strip_prefix("card")?.parse::<usize>().ok()
}

/// Resolve a non-PCI DRM device `(major, minor)` to the `cardN` enumerator used by
/// `Gpu::get_gpus()`, so multi-DRM SoCs (e.g. Raspberry Pi `card0=vc4`, `card1=v3d`)
/// match their GPU page and keep per-device `drm-client-id` namespaces distinct.
fn resolve_rdev_gpu_identifier(major: u32, minor: u32) -> GpuIdentifier {
    let drm_dir = format!("/sys/dev/char/{major}:{minor}/device/drm");
    if let Ok(entries) = std::fs::read_dir(drm_dir) {
        let mut best: Option<usize> = None;
        for entry in entries.flatten() {
            if let Some(name) = entry.file_name().to_str()
                && let Some(card_num) = parse_card_enumerator(name)
            {
                best = Some(best.map_or(card_num, |prev| prev.min(card_num)));
            }
        }
        if let Some(card_num) = best {
            return GpuIdentifier::Enumerator(card_num);
        }
    }

    if major == DRM_CHAR_MAJOR && minor < 64 {
        GpuIdentifier::Enumerator(minor as usize)
    } else {
        GpuIdentifier::default()
    }
}

fn resolve_gpu_identifier(
    pci_slot: Option<PciSlot>,
    rdev: Option<(u32, u32)>,
    cache: &mut HashMap<(u32, u32), GpuIdentifier>,
) -> GpuIdentifier {
    if let Some(slot) = pci_slot {
        return GpuIdentifier::PciSlot(slot);
    }
    let Some((major, minor)) = rdev else {
        return GpuIdentifier::default();
    };
    *cache
        .entry((major, minor))
        .or_insert_with(|| resolve_rdev_gpu_identifier(major, minor))
}

/// Read `/proc/<pid>/fdinfo/<fd>` into `stack_buf` (falling back to `overflow_buf` only
/// if the file fills `stack_buf`). Files exceeding `FDINFO_MAX_SIZE` are rejected rather
/// than parsed truncated.
fn read_fdinfo_at<'a>(
    fdinfo_dir_fd: RawFd,
    name: &CStr,
    stack_buf: &'a mut [u8; FDINFO_STACK_BUF_SIZE],
    overflow_buf: &'a mut Vec<u8>,
) -> Option<&'a str> {
    let raw_fd = retry_eintr(|| {
        // SAFETY: `fdinfo_dir_fd` is an open directory FD and `name` is a NUL-terminated C string.
        unsafe {
            libc::openat(
                fdinfo_dir_fd,
                name.as_ptr(),
                libc::O_RDONLY | libc::O_CLOEXEC,
            )
        }
    });
    if raw_fd < 0 {
        return None;
    }
    // SAFETY: `raw_fd` is a newly opened valid file descriptor.
    let file_fd = unsafe { OwnedFd::from_raw_fd(raw_fd) };

    let mut total = 0usize;
    while total < stack_buf.len() {
        let dst = &mut stack_buf[total..];
        // SAFETY: `file_fd` is open and `dst` is valid writable memory of length `dst.len()`.
        let n = unsafe { libc::read(file_fd.as_raw_fd(), dst.as_mut_ptr().cast(), dst.len()) };
        if n > 0 {
            total += n as usize;
        } else if n == 0 {
            return std::str::from_utf8(&stack_buf[..total]).ok();
        } else if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        } else {
            return None;
        }
    }

    overflow_buf.clear();
    overflow_buf.extend_from_slice(&stack_buf[..total]);
    let mut eof = false;
    while overflow_buf.len() < FDINFO_MAX_SIZE {
        let remaining = FDINFO_MAX_SIZE - overflow_buf.len();
        let to_read = remaining.min(stack_buf.len());
        // SAFETY: `file_fd` is open and `stack_buf[..to_read]` is valid writable memory.
        let n = unsafe { libc::read(file_fd.as_raw_fd(), stack_buf.as_mut_ptr().cast(), to_read) };
        if n > 0 {
            overflow_buf.extend_from_slice(&stack_buf[..n as usize]);
        } else if n == 0 {
            eof = true;
            break;
        } else if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
            continue;
        } else {
            return None;
        }
    }

    if !eof {
        // Probe one more byte to distinguish an exact `FDINFO_MAX_SIZE` file from truncation.
        let mut probe = [0u8; 1];
        loop {
            // SAFETY: `file_fd` is open and `probe` is 1 byte of valid writable memory.
            let n = unsafe { libc::read(file_fd.as_raw_fd(), probe.as_mut_ptr().cast(), 1) };
            if n == 0 {
                break;
            } else if n < 0 && std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            } else {
                return None;
            }
        }
    }

    std::str::from_utf8(overflow_buf).ok()
}

#[inline]
fn parse_ascii_usize(bytes: &[u8]) -> Option<usize> {
    if bytes.is_empty() {
        return None;
    }
    let mut value = 0usize;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        value = value.checked_mul(10)?.checked_add(usize::from(b - b'0'))?;
    }
    Some(value)
}

#[inline]
fn parse_drm_u64(value: &str) -> Option<u64> {
    value.split_ascii_whitespace().next()?.parse::<u64>().ok()
}

#[inline]
fn parse_drm_u32(value: &str) -> Option<u32> {
    value.split_ascii_whitespace().next()?.parse::<u32>().ok()
}

#[inline]
fn parse_drm_ns(value: &str) -> Option<u64> {
    let mut parts = value.split_ascii_whitespace();
    let num = parts.next()?.parse::<u64>().ok()?;
    match parts.next() {
        None | Some("ns") => Some(num),
        Some(_) => None,
    }
}

#[inline]
fn parse_drm_mem_bytes(value: &str) -> Option<u64> {
    let mut parts = value.split_ascii_whitespace();
    let num = parts.next()?.parse::<u64>().ok()?;
    let multiplier = match parts.next() {
        None | Some("B") => 1u64,
        Some("KiB") => 1024,
        Some("MiB") => 1024 * 1024,
        Some("GiB") => 1024 * 1024 * 1024,
        Some("TiB") => 1024 * 1024 * 1024 * 1024,
        Some(_) => return None,
    };
    Some(num.saturating_mul(multiplier))
}

/// Accumulates memory region stats preferring `drm-resident-*` (actual resident bytes,
/// matching `igt-gpu-tools` RSS/VRSS), falling back to `drm-memory-*` (amdgpu legacy)
/// and then `drm-total-*` when `resident` is not emitted.
#[derive(Default, Clone, Copy)]
struct MemAccumulator {
    has_any: bool,
    has_resident: bool,
    resident: u64,
    has_legacy: bool,
    legacy: u64,
    total: u64,
}

impl MemAccumulator {
    fn add_resident(&mut self, bytes: u64) {
        self.has_any = true;
        self.has_resident = true;
        self.resident = self.resident.saturating_add(bytes);
    }

    fn add_legacy(&mut self, bytes: u64) {
        self.has_any = true;
        self.has_legacy = true;
        self.legacy = self.legacy.saturating_add(bytes);
    }

    fn add_total(&mut self, bytes: u64) {
        self.has_any = true;
        self.total = self.total.saturating_add(bytes);
    }

    fn resolve(self) -> u64 {
        if self.has_resident {
            self.resident
        } else if self.has_legacy {
            self.legacy
        } else {
            self.total
        }
    }

    fn resolve_if_present(self) -> Option<u64> {
        self.has_any.then(|| self.resolve())
    }
}

#[derive(Default)]
struct ParsedDrmFdinfo<'a> {
    driver: Option<&'a str>,
    client_id: Option<u64>,
    pdev: Option<&'a str>,

    // Engine busy times (ns)
    engine_gfx_ns: u64,
    engine_render_ns: u64,
    engine_compute_ns: u64,
    engine_csd_ns: u64,
    engine_enc_ns: u64,
    engine_dec_ns: u64,
    engine_video_ns: u64,
    engine_npu_amdxdna_ns: u64,

    // Engine cycles (Xe); Option distinguishes omitted fields from real zero values.
    cycles_rcs: Option<u64>,
    total_cycles_rcs: Option<u64>,
    cycles_ccs: Option<u64>,
    total_cycles_ccs: Option<u64>,
    cycles_vcs: Option<u64>,
    total_cycles_vcs: Option<u64>,

    // Engine capacities (0 means absent -> normalized to 1)
    cap_gfx: u32,
    cap_render: u32,
    cap_compute: u32,
    cap_csd: u32,
    cap_enc: u32,
    cap_dec: u32,
    cap_video: u32,
    cap_rcs: u32,
    cap_ccs: u32,
    cap_vcs: u32,

    // Memory regions separated into dedicated VRAM vs host/shared memory
    mem_amdgpu_vram: MemAccumulator,
    mem_amdgpu_gtt: MemAccumulator,
    mem_i915_local: MemAccumulator,
    mem_system: MemAccumulator,
    mem_xe_vram: MemAccumulator,
    mem_xe_gtt: MemAccumulator,
    mem_memory: MemAccumulator,
}

impl ParsedDrmFdinfo<'_> {
    fn record_mem_region(&mut self, region: &str, bytes: u64, kind: MemStatKind) {
        let apply = |acc: &mut MemAccumulator| match kind {
            MemStatKind::Resident => acc.add_resident(bytes),
            MemStatKind::Legacy => acc.add_legacy(bytes),
            MemStatKind::Total => acc.add_total(bytes),
        };

        if region == "memory" {
            apply(&mut self.mem_memory);
        } else if region == "gtt" {
            apply(&mut self.mem_xe_gtt);
            apply(&mut self.mem_amdgpu_gtt);
        } else if region.starts_with("vram") {
            apply(&mut self.mem_xe_vram);
            if region == "vram" {
                apply(&mut self.mem_amdgpu_vram);
            }
        } else if region.starts_with("local") {
            apply(&mut self.mem_i915_local);
        } else if region.starts_with("system") {
            apply(&mut self.mem_system);
        }
    }
}

#[derive(Clone, Copy)]
enum MemStatKind {
    Resident,
    Legacy,
    Total,
}

fn parse_drm_fdinfo(content: &str) -> ParsedDrmFdinfo<'_> {
    let mut parsed = ParsedDrmFdinfo::default();

    for line in content.lines() {
        let Some(rest) = line.trim_start().strip_prefix("drm-") else {
            continue;
        };
        let Some((raw_drm_key, raw_value)) = rest.split_once(':') else {
            continue;
        };
        let drm_key = raw_drm_key.trim_end();
        let value = raw_value.trim();

        match drm_key {
            "driver" => parsed.driver = Some(value),
            "client-id" => parsed.client_id = parse_drm_u64(value),
            "pdev" => parsed.pdev = Some(value),
            _ if drm_key.starts_with("engine-capacity-") => {
                let engine = &drm_key["engine-capacity-".len()..];
                if let Some(cap) = parse_drm_u32(value) {
                    match engine {
                        "gfx" => parsed.cap_gfx = cap,
                        "render" => parsed.cap_render = cap,
                        "compute" => parsed.cap_compute = cap,
                        "csd" => parsed.cap_csd = cap,
                        "enc" => parsed.cap_enc = cap,
                        "dec" => parsed.cap_dec = cap,
                        "video" => parsed.cap_video = cap,
                        "rcs" => parsed.cap_rcs = cap,
                        "ccs" => parsed.cap_ccs = cap,
                        "vcs" => parsed.cap_vcs = cap,
                        _ => {}
                    }
                }
            }
            _ if drm_key.starts_with("engine-") => {
                let engine = &drm_key["engine-".len()..];
                if let Some(ns) = parse_drm_ns(value) {
                    match engine {
                        "gfx" => parsed.engine_gfx_ns = ns,
                        "render" => parsed.engine_render_ns = ns,
                        "compute" => parsed.engine_compute_ns = ns,
                        "csd" => parsed.engine_csd_ns = ns,
                        "enc" => parsed.engine_enc_ns = ns,
                        "dec" => parsed.engine_dec_ns = ns,
                        "video" => parsed.engine_video_ns = ns,
                        "npu-amdxdna" => parsed.engine_npu_amdxdna_ns = ns,
                        _ => {}
                    }
                }
            }
            _ if drm_key.starts_with("cycles-") => {
                let engine = &drm_key["cycles-".len()..];
                if let Some(cycles) = parse_drm_u64(value) {
                    match engine {
                        "rcs" => parsed.cycles_rcs = Some(cycles),
                        "ccs" => parsed.cycles_ccs = Some(cycles),
                        "vcs" => parsed.cycles_vcs = Some(cycles),
                        _ => {}
                    }
                }
            }
            _ if drm_key.starts_with("total-cycles-") => {
                let engine = &drm_key["total-cycles-".len()..];
                if let Some(cycles) = parse_drm_u64(value) {
                    match engine {
                        "rcs" => parsed.total_cycles_rcs = Some(cycles),
                        "ccs" => parsed.total_cycles_ccs = Some(cycles),
                        "vcs" => parsed.total_cycles_vcs = Some(cycles),
                        _ => {}
                    }
                }
            }
            _ if drm_key.starts_with("resident-") => {
                let region = &drm_key["resident-".len()..];
                if let Some(bytes) = parse_drm_mem_bytes(value) {
                    parsed.record_mem_region(region, bytes, MemStatKind::Resident);
                }
            }
            _ if drm_key.starts_with("total-") => {
                let region = &drm_key["total-".len()..];
                if let Some(bytes) = parse_drm_mem_bytes(value) {
                    parsed.record_mem_region(region, bytes, MemStatKind::Total);
                }
            }
            _ if drm_key.starts_with("memory-") => {
                let region = &drm_key["memory-".len()..];
                if matches!(region, "gtt" | "vram")
                    && let Some(bytes) = parse_drm_mem_bytes(value)
                {
                    parsed.record_mem_region(region, bytes, MemStatKind::Legacy);
                }
            }
            _ => {}
        }
    }

    parsed
}

fn record_parsed_fdinfo(
    pid: libc::pid_t,
    fd_num: usize,
    rdev: Option<(u32, u32)>,
    content: &str,
    rdev_gpu_cache: &mut HashMap<(u32, u32), GpuIdentifier>,
    stats: &mut DrmUsageStats,
) {
    let parsed = parse_drm_fdinfo(content);
    let Some(driver) = parsed.driver else {
        return;
    };

    let pci_slot = parsed.pdev.and_then(|field| PciSlot::from_str(field).ok());

    if driver == "amdxdna_accel_driver" {
        let npu_slot = pci_slot.unwrap_or_default();
        let npu_stats = NpuUsageStats::AmdxdnaStats {
            usage_ns: parsed.engine_npu_amdxdna_ns,
            mem_bytes: parsed.mem_memory.resolve(),
        };
        trace!("Successfully got NPU statistics from fdinfo {pid}/{fd_num}");
        stats
            .npu
            .entry(npu_slot)
            .and_modify(|existing| *existing = existing.greater(&npu_stats))
            .or_insert(npu_stats);
        return;
    }

    // Per kernel drm-usage-stats.rst and igt_parse_drm_fdinfo, `drm-client-id` is
    // mandatory for identifying distinct vs duplicated DRM file descriptions.
    let Some(client_id) = parsed.client_id else {
        return;
    };

    let gpu_stats = match driver {
        "amdgpu" => {
            let vram = parsed.mem_amdgpu_vram.resolve_if_present();
            let gtt = parsed.mem_amdgpu_gtt.resolve();
            Some(GpuDriverStats::AmdgpuStats {
                gfx: EngineNs::new(parsed.engine_gfx_ns, parsed.cap_gfx),
                compute: EngineNs::new(parsed.engine_compute_ns, parsed.cap_compute),
                enc: EngineNs::new(parsed.engine_enc_ns, parsed.cap_enc),
                dec: EngineNs::new(parsed.engine_dec_ns, parsed.cap_dec),
                combined_media: false,
                mem_bytes: vram.unwrap_or(0).saturating_add(gtt),
                vram_bytes: vram,
            })
        }
        "i915" => {
            let local = parsed.mem_i915_local.resolve_if_present();
            let system = parsed.mem_system.resolve();
            Some(GpuDriverStats::I915Stats {
                render: EngineNs::new(parsed.engine_render_ns, parsed.cap_render),
                compute: EngineNs::new(parsed.engine_compute_ns, parsed.cap_compute),
                video: EngineNs::new(parsed.engine_video_ns, parsed.cap_video),
                mem_bytes: local.unwrap_or(0).saturating_add(system),
                vram_bytes: local,
            })
        }
        "v3d" => Some(GpuDriverStats::V3dStats {
            render: EngineNs::new(parsed.engine_render_ns, parsed.cap_render),
            compute: EngineNs::new(parsed.engine_csd_ns, parsed.cap_csd),
            mem_bytes: parsed.mem_memory.resolve(),
        }),
        "xe" => {
            let vram = parsed.mem_xe_vram.resolve_if_present();
            let gtt = parsed.mem_xe_gtt.resolve();
            let system = parsed.mem_system.resolve();
            Some(GpuDriverStats::XeStats {
                render: parsed
                    .cycles_rcs
                    .zip(parsed.total_cycles_rcs)
                    .map(|(busy, total)| EngineCycles::new(busy, total, parsed.cap_rcs)),
                compute: parsed
                    .cycles_ccs
                    .zip(parsed.total_cycles_ccs)
                    .map(|(busy, total)| EngineCycles::new(busy, total, parsed.cap_ccs)),
                video: parsed
                    .cycles_vcs
                    .zip(parsed.total_cycles_vcs)
                    .map(|(busy, total)| EngineCycles::new(busy, total, parsed.cap_vcs)),
                mem_bytes: vram.unwrap_or(0).saturating_add(gtt).saturating_add(system),
                vram_bytes: vram,
            })
        }
        _ => None,
    };

    if let Some(driver_stats) = gpu_stats {
        let gpu_id = resolve_gpu_identifier(pci_slot, rdev, rdev_gpu_cache);
        trace!("Successfully got GPU statistics from fdinfo {pid}/{fd_num}");
        stats
            .gpu
            .entry(gpu_id)
            .or_default()
            .insert_client(GpuClientId::Drm(client_id), driver_stats);
    }
}

/// Format `/proc/<pid>/<subdir>\0` directly on the stack to avoid heap allocation per process.
fn format_proc_subdir<'a>(
    pid: libc::pid_t,
    subdir: &[u8],
    buf: &'a mut [u8; 40],
) -> Option<&'a CStr> {
    if pid <= 0 {
        return None;
    }

    let prefix = b"/proc/";
    let mut pos = prefix.len();
    buf[..pos].copy_from_slice(prefix);

    let mut digits = [0u8; 20];
    let mut digit_count = 0usize;
    let mut n = pid as u64;
    while n > 0 {
        digits[digit_count] = b'0' + (n % 10) as u8;
        n /= 10;
        digit_count += 1;
    }
    for i in (0..digit_count).rev() {
        buf[pos] = digits[i];
        pos += 1;
    }

    buf[pos] = b'/';
    pos += 1;
    if pos + subdir.len() + 1 > buf.len() {
        return None;
    }
    buf[pos..pos + subdir.len()].copy_from_slice(subdir);
    pos += subdir.len();
    buf[pos] = 0;

    CStr::from_bytes_with_nul(&buf[..=pos]).ok()
}

#[must_use]
pub fn collect_drm_usage_stats(pid: libc::pid_t, scratch: &mut FdinfoScratch) -> DrmUsageStats {
    let mut fd_path_buf = [0u8; 40];
    let Some(fd_path) = format_proc_subdir(pid, b"fd", &mut fd_path_buf) else {
        return DrmUsageStats::default();
    };
    let Some(fd_dir_fd) = open_dir_cstr(fd_path) else {
        return DrmUsageStats::default();
    };

    collect_drm_usage_stats_from_fd_dir(
        pid,
        fd_dir_fd,
        scratch,
        || {
            let mut fdinfo_path_buf = [0u8; 40];
            let fdinfo_path = format_proc_subdir(pid, b"fdinfo", &mut fdinfo_path_buf)?;
            open_dir_cstr(fdinfo_path)
        },
        classify_drm_fd,
    )
}

fn collect_drm_usage_stats_from_fd_dir(
    pid: libc::pid_t,
    fd_dir_fd: OwnedFd,
    scratch: &mut FdinfoScratch,
    mut open_fdinfo_dir: impl FnMut() -> Option<OwnedFd>,
    mut classify_fd: impl FnMut(RawFd, &CStr, &mut [u8; LINK_BUF_SIZE]) -> Option<(u32, u32)>,
) -> DrmUsageStats {
    let fd_dir_raw = fd_dir_fd.as_raw_fd();
    let mut fdinfo_dir: Option<OwnedFd> = None;
    let mut stats = DrmUsageStats::default();

    let FdinfoScratch {
        dirent_buf,
        link_buf,
        stack_buf,
        overflow_buf,
        rdev_gpu_cache,
    } = scratch;

    for_each_dir_entry(fd_dir_raw, dirent_buf, |name| {
        let name_bytes = name.to_bytes();
        if !name_bytes.first().is_some_and(u8::is_ascii_digit) {
            return ControlFlow::Continue(());
        }

        let Some(rdev) = classify_fd(fd_dir_raw, name, link_buf) else {
            return ControlFlow::Continue(());
        };

        let fdinfo_raw = if let Some(ref dir) = fdinfo_dir {
            dir.as_raw_fd()
        } else {
            let Some(dir) = open_fdinfo_dir() else {
                return ControlFlow::Break(());
            };
            let raw = dir.as_raw_fd();
            fdinfo_dir = Some(dir);
            raw
        };

        let Some(fd_num) = parse_ascii_usize(name_bytes) else {
            return ControlFlow::Continue(());
        };

        let Some(content) = read_fdinfo_at(fdinfo_raw, name, stack_buf, overflow_buf) else {
            trace!("couldn't read fdinfo for {pid}/{fd_num}, skipping…");
            return ControlFlow::Continue(());
        };

        record_parsed_fdinfo(pid, fd_num, Some(rdev), content, rdev_gpu_cache, &mut stats);
        ControlFlow::Continue(())
    });

    stats
}

#[cfg(test)]
fn collect_drm_usage_stats_from_path(
    pid: libc::pid_t,
    proc_dir: &std::path::Path,
    classify_fd: impl FnMut(RawFd, &CStr, &mut [u8; LINK_BUF_SIZE]) -> Option<(u32, u32)>,
) -> DrmUsageStats {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    let Ok(c_path) = CString::new(proc_dir.as_os_str().as_bytes()) else {
        return DrmUsageStats::default();
    };
    let Some(pid_dir) = open_dir_cstr(&c_path) else {
        return DrmUsageStats::default();
    };
    let Some(fd_dir_fd) = open_dir_at(pid_dir.as_raw_fd(), c"fd") else {
        return DrmUsageStats::default();
    };
    let mut scratch = FdinfoScratch::default();
    collect_drm_usage_stats_from_fd_dir(
        pid,
        fd_dir_fd,
        &mut scratch,
        || open_dir_at(pid_dir.as_raw_fd(), c"fdinfo"),
        classify_fd,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use std::path::PathBuf;

    fn record_test(pid: libc::pid_t, fd_num: usize, content: &str, stats: &mut DrmUsageStats) {
        let mut cache = HashMap::new();
        record_parsed_fdinfo(pid, fd_num, None, content, &mut cache, stats);
    }

    #[test]
    fn drm_and_accel_devices_are_classified_by_mode_and_major() {
        assert!(is_drm_device(0o20_666, DRM_CHAR_MAJOR));
        assert!(is_drm_device(0o20_666, ACCEL_CHAR_MAJOR));
        assert!(!is_drm_device(0o20_666, 1));
        assert!(!is_drm_device(0o100_644, DRM_CHAR_MAJOR));
    }

    #[test]
    fn fd_target_prefilter_skips_non_dev_and_common_non_drm_nodes() {
        assert!(should_stat_fd_target(b"/dev/dri/renderD128"));
        assert!(should_stat_fd_target(b"/dev/dri/card0"));
        assert!(should_stat_fd_target(b"/dev/renderD128"));
        assert!(should_stat_fd_target(b"/dev/accel/accel0"));
        assert!(should_stat_fd_target(b"/dev/dri/renderD128 (deleted)"));

        assert!(!should_stat_fd_target(b"socket:[12345]"));
        assert!(!should_stat_fd_target(b"pipe:[12345]"));
        assert!(!should_stat_fd_target(b"anon_inode:[eventfd]"));
        assert!(!should_stat_fd_target(b"/run/user/1000/gvfs/sftp:host=x/a"));
        assert!(!should_stat_fd_target(b"/mnt/9p/project/dev/file.rs"));
        assert!(!should_stat_fd_target(b"/dev/null"));
        assert!(!should_stat_fd_target(b"/dev/shm/wayland-0"));
        assert!(!should_stat_fd_target(b"/dev/pts/3"));
    }

    #[test]
    fn format_proc_subdir_rejects_interior_nul() {
        let mut buf = [0u8; 40];
        assert!(format_proc_subdir(123, b"fd\0evil", &mut buf).is_none());
        assert_eq!(
            format_proc_subdir(123, b"fd", &mut buf).unwrap(),
            c"/proc/123/fd"
        );
    }

    #[test]
    fn parse_card_enumerator_extracts_card_index() {
        assert_eq!(parse_card_enumerator("card0"), Some(0));
        assert_eq!(parse_card_enumerator("card1"), Some(1));
        assert_eq!(parse_card_enumerator("card12"), Some(12));
        assert_eq!(parse_card_enumerator("renderD128"), None);
        assert_eq!(parse_card_enumerator("card0-HDMI-A-1"), None);
    }

    #[test]
    fn parses_memory_units_and_xe_gtt_vram_and_capacities() {
        let content = "\
drm-driver:\txe
drm-client-id:\t42
drm-pdev:\t0000:00:02.0
drm-cycles-rcs:\t100
drm-total-cycles-rcs:\t1000
drm-cycles-ccs:\t200
drm-total-cycles-ccs:\t1000
drm-engine-capacity-ccs:\t4
drm-cycles-vcs:\t300
drm-total-cycles-vcs:\t1000
drm-engine-capacity-vcs:\t2
drm-total-system:\t512 MiB
drm-total-gtt:\t10 KiB
drm-total-vram0:\t2 MiB
drm-total-vram1:\t1 GiB
";
        let mut stats = DrmUsageStats::default();
        record_test(1000, 5, content, &mut stats);

        let gpu = stats.gpu.values().next().unwrap();
        let GpuDriverStats::XeStats {
            render,
            compute,
            video,
            mem_bytes,
            vram_bytes,
        } = gpu.clients[&GpuClientId::Drm(42)].driver_stats
        else {
            panic!();
        };

        assert_eq!(render, Some(EngineCycles::new(100, 1000, 1)));
        assert_eq!(compute, Some(EngineCycles::new(200, 1000, 4)));
        assert_eq!(video, Some(EngineCycles::new(300, 1000, 2)));
        assert_eq!(vram_bytes, Some(2 * 1024 * 1024 + 1024 * 1024 * 1024));
        assert_eq!(
            mem_bytes,
            512 * 1024 * 1024 + 10 * 1024 + 2 * 1024 * 1024 + 1024 * 1024 * 1024
        );
        assert_eq!(gpu.vram_usage(), 2 * 1024 * 1024 + 1024 * 1024 * 1024);

        let integrated = "\
drm-driver:\txe
drm-client-id:\t43
drm-pdev:\t0000:00:02.0
drm-cycles-rcs:\t10
drm-total-cycles-rcs:\t100
drm-total-system:\t256 MiB
drm-resident-system:\t64 MiB
drm-total-gtt:\t32 MiB
drm-resident-gtt:\t16 MiB
";
        let mut integrated_stats = DrmUsageStats::default();
        record_test(1000, 6, integrated, &mut integrated_stats);
        let integrated_gpu = integrated_stats.gpu.values().next().unwrap();
        let GpuDriverStats::XeStats {
            mem_bytes,
            vram_bytes,
            ..
        } = integrated_gpu.clients[&GpuClientId::Drm(43)].driver_stats
        else {
            panic!();
        };
        assert_eq!(vram_bytes, None);
        assert_eq!(mem_bytes, (64 + 16) * 1024 * 1024);
        assert_eq!(integrated_gpu.vram_usage(), (64 + 16) * 1024 * 1024);
    }

    #[test]
    fn xe_distinguishes_omitted_engine_cycles_from_zero() {
        let content = "\
drm-driver:\txe
drm-client-id:\t43
drm-pdev:\t0000:00:02.0
drm-cycles-rcs:\t0
drm-total-cycles-rcs:\t1000
drm-cycles-ccs:\t50
";
        let mut stats = DrmUsageStats::default();
        record_test(1000, 6, content, &mut stats);

        let gpu = stats.gpu.values().next().unwrap();
        let GpuDriverStats::XeStats {
            render,
            compute,
            video,
            ..
        } = gpu.clients[&GpuClientId::Drm(43)].driver_stats
        else {
            panic!();
        };

        assert_eq!(render, Some(EngineCycles::new(0, 1000, 1)));
        // Missing total-cycles or missing both keys must remain None.
        assert_eq!(compute, None);
        assert_eq!(video, None);
    }

    #[test]
    fn parses_i915_engines_capacities_resident_memory_and_discrete_vram() {
        let content = "\
drm-driver:\ti915
drm-client-id:\t7
drm-pdev:\t0000:00:02.0
drm-engine-render:\t500000000 ns
drm-engine-compute:\t800000000 ns
drm-engine-capacity-compute:\t4
drm-engine-video:\t200000000 ns
drm-engine-capacity-video:\t2
drm-total-local0:\t256 MiB
drm-resident-local0:\t128 MiB
drm-total-system0:\t8192 KiB
drm-resident-system0:\t4096 KiB
";
        let mut stats = DrmUsageStats::default();
        record_test(1000, 3, content, &mut stats);

        let gpu = stats.gpu.values().next().unwrap();
        let GpuDriverStats::I915Stats {
            render,
            compute,
            video,
            mem_bytes,
            vram_bytes,
        } = gpu.clients[&GpuClientId::Drm(7)].driver_stats
        else {
            panic!();
        };

        assert_eq!(render, EngineNs::new(500_000_000, 1));
        assert_eq!(compute, EngineNs::new(800_000_000, 4));
        assert_eq!(video, EngineNs::new(200_000_000, 2));
        assert_eq!(vram_bytes, Some(128 * 1024 * 1024));
        assert_eq!(mem_bytes, 128 * 1024 * 1024 + 4096 * 1024);
        assert_eq!(gpu.vram_usage(), 128 * 1024 * 1024);
    }

    #[test]
    fn parses_v3d_render_and_compute_csd_with_rdev_fallback() {
        let content = "\
drm-driver:\tv3d
drm-client-id:\t11
drm-engine-render:\t300000000 ns
drm-engine-csd:\t600000000 ns
drm-engine-capacity-csd:\t2
drm-total-memory:\t64 MiB
drm-resident-memory:\t32 MiB
";
        let mut stats = DrmUsageStats::default();
        let mut cache = HashMap::from([((DRM_CHAR_MAJOR, 128), GpuIdentifier::Enumerator(1))]);
        record_parsed_fdinfo(
            1000,
            4,
            Some((DRM_CHAR_MAJOR, 128)),
            content,
            &mut cache,
            &mut stats,
        );

        let gpu = stats.gpu.get(&GpuIdentifier::Enumerator(1)).unwrap();
        let GpuDriverStats::V3dStats {
            render,
            compute,
            mem_bytes,
        } = gpu.clients[&GpuClientId::Drm(11)].driver_stats
        else {
            panic!();
        };
        assert_eq!(render, EngineNs::new(300_000_000, 1));
        assert_eq!(compute, EngineNs::new(600_000_000, 2));
        assert_eq!(mem_bytes, 32 * 1024 * 1024);
    }

    #[test]
    fn distinct_clients_survive_duplicates_deduplicate_and_missing_client_id_is_rejected() {
        let make = |client: Option<u64>, busy: u64| {
            let mut s = format!(
                "drm-driver:\txe\ndrm-pdev:\t0000:00:02.0\ndrm-cycles-rcs:\t{busy}\ndrm-total-cycles-rcs:\t10000\n"
            );
            if let Some(c) = client {
                s.push_str(&format!("drm-client-id:\t{c}\n"));
            }
            s
        };
        let mut stats = DrmUsageStats::default();
        record_test(43997, 274, &make(Some(263), 0), &mut stats);
        record_test(43997, 304, &make(Some(266), 8000), &mut stats);
        record_test(43997, 305, &make(Some(266), 8001), &mut stats);
        record_test(43997, 1, &make(None, 1), &mut stats);
        record_test(43997, 2, &make(None, 2), &mut stats);
        record_test(43997, 3, &make(Some(0), 3), &mut stats);

        let gpu = stats.gpu.values().next().unwrap();
        assert_eq!(gpu.clients.len(), 3);
        let GpuDriverStats::XeStats { render, .. } =
            gpu.clients[&GpuClientId::Drm(266)].driver_stats
        else {
            panic!();
        };
        assert_eq!(render, Some(EngineCycles::new(8000, 10000, 1)));
    }

    #[test]
    fn parses_amdgpu_prefers_resident_and_avoids_double_counting_legacy_and_total() {
        let resident = "\
drm-driver:\tamdgpu
drm-client-id:\t1
drm-pdev:\t0000:03:00.0
drm-engine-gfx:\t100 ns
drm-memory-vram:\t128 MiB
drm-memory-gtt:\t32 MiB
drm-total-vram:\t128 MiB
drm-total-gtt:\t32 MiB
drm-resident-vram:\t64 MiB
drm-resident-gtt:\t16 MiB
";
        let mut stats = DrmUsageStats::default();
        record_test(1000, 4, resident, &mut stats);
        let gpu = stats.gpu.values().next().unwrap();
        assert_eq!(gpu.mem(), Some(80 * 1024 * 1024));
        assert_eq!(gpu.vram_usage(), 64 * 1024 * 1024);

        let legacy = "\
drm-driver:\tamdgpu
drm-client-id:\t2
drm-pdev:\t0000:03:00.0
drm-engine-gfx:\t100 ns
drm-memory-vram:\t64 MiB
drm-memory-gtt:\t16 MiB
drm-total-vram:\t64 MiB
drm-total-gtt:\t16 MiB
";
        let mut stats = DrmUsageStats::default();
        record_test(1000, 4, legacy, &mut stats);
        assert_eq!(
            stats.gpu.values().next().unwrap().mem(),
            Some(80 * 1024 * 1024)
        );

        let modern = "\
drm-driver:\tamdgpu
drm-client-id:\t3
drm-pdev:\t0000:03:00.0
drm-engine-gfx:\t100 ns
drm-total-vram:\t1 GiB
drm-total-gtt:\t256 MiB
";
        let mut stats = DrmUsageStats::default();
        record_test(1000, 4, modern, &mut stats);
        assert_eq!(
            stats.gpu.values().next().unwrap().mem(),
            Some(1024 * 1024 * 1024 + 256 * 1024 * 1024)
        );
    }

    struct ProcFixture(PathBuf);
    impl ProcFixture {
        fn new() -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "resources-fdinfo-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            std::fs::create_dir(&path).unwrap();
            std::fs::create_dir(path.join("fdinfo")).unwrap();
            std::fs::create_dir(path.join("fd")).unwrap();
            Self(path)
        }
    }
    impl Drop for ProcFixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn skips_broken_links_and_handles_large_and_oversized_fdinfo() {
        let fixture = ProcFixture::new();
        let padding = "ignored-key:\t".to_owned() + &"x".repeat(5000) + "\n";
        let large_xe = format!(
            "{padding}drm-driver:\txe\ndrm-client-id:\t99\ndrm-pdev:\t0000:00:02.0\n\
             drm-cycles-rcs:\t500\ndrm-total-cycles-rcs:\t1000\n"
        );
        std::fs::write(fixture.0.join("fdinfo/10"), large_xe).unwrap();
        symlink(
            "/dev/dri/resources-test-missing-render-node",
            fixture.0.join("fd/10"),
        )
        .unwrap();

        let oversized = format!(
            "drm-driver:\txe\ndrm-client-id:\t100\ndrm-pdev:\t0000:01:00.0\npadding:\t{}\n",
            "x".repeat(FDINFO_MAX_SIZE)
        );
        std::fs::write(fixture.0.join("fdinfo/12"), oversized).unwrap();
        symlink("/dev/null", fixture.0.join("fd/12")).unwrap();

        let npu = "\
drm-driver:\tamdxdna_accel_driver
drm-client-id:\t5
drm-pdev:\t0000:c4:00.1
drm-engine-npu-amdxdna:\t250000 ns
drm-total-memory:\t32 MiB
";
        std::fs::write(fixture.0.join("fdinfo/11"), npu).unwrap();
        symlink("/dev/null", fixture.0.join("fd/11")).unwrap();

        // Production classifier must skip broken/non-DRM symlinks without reading fdinfo.
        assert!(
            collect_drm_usage_stats_from_path(1234, &fixture.0, classify_drm_fd)
                .gpu
                .is_empty()
        );

        let stats = collect_drm_usage_stats_from_path(1234, &fixture.0, |_, _, _| {
            Some((DRM_CHAR_MAJOR, 0))
        });
        assert_eq!(stats.gpu.len(), 1);
        assert_eq!(stats.npu.len(), 1);
        let NpuUsageStats::AmdxdnaStats {
            usage_ns,
            mem_bytes,
        } = *stats.npu.values().next().unwrap();
        assert_eq!(usage_ns, 250_000);
        assert_eq!(mem_bytes, 32 * 1024 * 1024);
    }
}
