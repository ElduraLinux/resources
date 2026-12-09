use std::collections::{BTreeMap, HashSet};
use std::fmt::Display;

use serde::{Deserialize, Serialize};

use crate::pci_slot::PciSlot;
use crate::units::{IntegerPercentage, cycles_delta_to_usage_fraction, ns_delta_to_usage_fraction};
use crate::util::monotonic_as_nanos;

#[derive(Debug, Clone, Hash, PartialEq, Eq, Serialize, Deserialize, Copy, PartialOrd, Ord)]
pub enum GpuIdentifier {
    PciSlot(PciSlot),
    Enumerator(usize),
}

impl Default for GpuIdentifier {
    fn default() -> Self {
        GpuIdentifier::Enumerator(0)
    }
}

impl Display for GpuIdentifier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GpuIdentifier::PciSlot(pci_slot) => write!(f, "{pci_slot}"),
            GpuIdentifier::Enumerator(enumerator) => write!(f, "{enumerator}"),
        }
    }
}

/// Identity of one GPU client, scoped to a GPU.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq, Serialize, Deserialize, PartialOrd, Ord)]
pub enum GpuClientId {
    /// Mandatory `drm-client-id` from DRM fdinfo. Assigned from a monotonic kernel
    /// counter, identifying one open `struct drm_file` without reuse.
    Drm(u64),
    /// Gauge-style per-process statistics (NVML), where no per-client identity exists.
    Process(libc::pid_t),
}

/// One observation of a client, timestamped in nanoseconds on `CLOCK_MONOTONIC`.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuClientSnapshot {
    pub driver_stats: GpuDriverStats,
    pub timestamp_ns: u64,
}

impl GpuClientSnapshot {
    pub fn retain_busy_high_water(&mut self, id: GpuClientId, old: &Self) {
        if !matches!(id, GpuClientId::Drm(_)) || self.timestamp_ns < old.timestamp_ns {
            return;
        }
        self.driver_stats.retain_busy_high_water(&old.driver_stats);
    }
}

/// The distinct clients observed for one GPU during one scan.
#[derive(Debug, Clone, Default, Hash, PartialEq, Eq, Serialize, Deserialize)]
pub struct GpuClientSnapshots {
    pub clients: BTreeMap<GpuClientId, GpuClientSnapshot>,
}

impl GpuClientSnapshots {
    #[must_use]
    pub fn from_client(id: GpuClientId, driver_stats: GpuDriverStats) -> Self {
        let mut snapshots = Self::default();
        snapshots.insert_client(id, driver_stats);
        snapshots
    }

    pub fn insert_client(&mut self, id: GpuClientId, driver_stats: GpuDriverStats) {
        // Keep one complete sample per client. Repeated FD observations of the same
        // client must not add load or mix counters from different reads.
        self.clients.entry(id).or_insert_with(|| GpuClientSnapshot {
            driver_stats,
            timestamp_ns: monotonic_as_nanos(),
        });
    }

    pub fn merge_observation(&mut self, id: GpuClientId, sample: GpuClientSnapshot) {
        self.clients.entry(id).or_insert(sample);
    }

    pub fn retain_busy_high_water(&mut self, old: &Self) {
        for (id, sample) in &mut self.clients {
            if let Some(previous) = old.clients.get(id) {
                sample.retain_busy_high_water(*id, previous);
            }
        }
    }

    pub fn combine_media_engines(&mut self) {
        for sample in self.clients.values_mut() {
            sample.driver_stats.combine_media_engines();
        }
    }

    /// Usage of all clients of this GPU, relative to `old`.
    #[must_use]
    pub fn fractions(&self, old: &Self) -> GpuFractions {
        let mut totals = EngineFractions::default();
        for (id, sample) in &self.clients {
            if let Some(fractions) = client_fractions(sample, old.clients.get(id)) {
                totals.add_assign(fractions);
            }
        }

        totals.into_gpu_fractions()
    }

    /// Total GPU memory across this GPU's distinct clients (duplicate FDs for the
    /// same `drm-client-id` are already deduplicated in `clients`).
    #[must_use]
    pub fn mem(&self) -> Option<u64> {
        let mut has_mem = false;
        let mut total = 0u64;
        for sample in self.clients.values() {
            if let Some(mem) = sample.driver_stats.mem() {
                has_mem = true;
                total = total.saturating_add(mem);
            }
        }
        has_mem.then_some(total)
    }

    /// Device-wide VRAM usage fallback across distinct clients.
    ///
    /// On discrete GPUs that expose dedicated VRAM regions (`local*` on i915,
    /// `vram*` on xe/amdgpu, or NVML VRAM), only device-local VRAM is summed so
    /// host system/GTT allocations are not counted against discrete `total_vram`.
    /// On integrated/UMA GPUs with no dedicated VRAM region, falls back to total
    /// GPU memory (`system*` / `gtt` / `memory`).
    #[must_use]
    pub fn vram_usage(&self) -> u64 {
        let mut has_dedicated_vram = false;
        let mut dedicated_vram = 0u64;
        let mut total_mem = 0u64;
        for sample in self.clients.values() {
            if let Some(vram) = sample.driver_stats.vram() {
                has_dedicated_vram = true;
                dedicated_vram = dedicated_vram.saturating_add(vram);
            }
            if let Some(mem) = sample.driver_stats.mem() {
                total_mem = total_mem.saturating_add(mem);
            }
        }
        if has_dedicated_vram {
            dedicated_vram
        } else {
            total_mem
        }
    }
}

#[derive(Debug, Default, Clone, Copy)]
pub struct GpuFractions {
    pub gfx: f32,
    pub enc: f32,
    pub dec: f32,
}

impl GpuFractions {
    #[must_use]
    pub fn clamped(self) -> Self {
        Self {
            gfx: self.gfx.clamp(0.0, 1.0),
            enc: self.enc.clamp(0.0, 1.0),
            dec: self.dec.clamp(0.0, 1.0),
        }
    }
}

/// Combined per-process or per-app GPU utilization and deduplicated memory usage.
#[derive(Debug, Default, Clone, Copy)]
pub struct GpuUsageSummary {
    pub fractions: GpuFractions,
    pub mem_bytes: u64,
}

#[derive(Debug, Default, Clone, Copy)]
struct EngineFractions {
    render: f32,
    compute: f32,
    enc: f32,
    dec: f32,
}

impl EngineFractions {
    fn add_assign(&mut self, other: Self) {
        self.render += other.render;
        self.compute += other.compute;
        self.enc += other.enc;
        self.dec += other.dec;
    }

    fn into_gpu_fractions(self) -> GpuFractions {
        GpuFractions {
            // Render and compute share one graphics metric in the UI; take the
            // busier engine after aggregating clients, not per client.
            gfx: self.render.max(self.compute),
            enc: self.enc,
            dec: self.dec,
        }
    }
}

fn client_fractions(
    sample: &GpuClientSnapshot,
    previous: Option<&GpuClientSnapshot>,
) -> Option<EngineFractions> {
    // NVML reports an instantaneous utilization gauge rather than a cumulative counter.
    if let GpuDriverStats::NvidiaStats {
        gfx_percentage,
        enc_percentage,
        dec_percentage,
        ..
    } = sample.driver_stats
    {
        return Some(EngineFractions {
            render: gfx_percentage.fraction(),
            compute: 0.0,
            enc: enc_percentage.fraction(),
            dec: dec_percentage.fraction(),
        });
    }

    let previous = previous?;
    if sample.timestamp_ns < previous.timestamp_ns {
        return None;
    }
    let elapsed_ns = sample.timestamp_ns.saturating_sub(previous.timestamp_ns);

    Some(match (&sample.driver_stats, &previous.driver_stats) {
        (
            GpuDriverStats::AmdgpuStats {
                gfx_ns: new_gfx,
                enc_ns: new_enc,
                dec_ns: new_dec,
                ..
            },
            GpuDriverStats::AmdgpuStats {
                gfx_ns: old_gfx,
                enc_ns: old_enc,
                dec_ns: old_dec,
                ..
            },
        ) => EngineFractions {
            render: ns_delta_to_usage_fraction(*new_gfx, *old_gfx, elapsed_ns).unwrap_or_default(),
            compute: 0.0,
            enc: ns_delta_to_usage_fraction(*new_enc, *old_enc, elapsed_ns).unwrap_or_default(),
            dec: ns_delta_to_usage_fraction(*new_dec, *old_dec, elapsed_ns).unwrap_or_default(),
        },
        (
            GpuDriverStats::I915Stats {
                gfx_ns: new_gfx,
                video_ns: new_video,
                ..
            },
            GpuDriverStats::I915Stats {
                gfx_ns: old_gfx,
                video_ns: old_video,
                ..
            },
        ) => EngineFractions {
            render: ns_delta_to_usage_fraction(*new_gfx, *old_gfx, elapsed_ns).unwrap_or_default(),
            compute: 0.0,
            enc: ns_delta_to_usage_fraction(*new_video, *old_video, elapsed_ns).unwrap_or_default(),
            dec: 0.0,
        },
        (
            GpuDriverStats::V3dStats {
                gfx_ns: new_gfx, ..
            },
            GpuDriverStats::V3dStats {
                gfx_ns: old_gfx, ..
            },
        ) => EngineFractions {
            render: ns_delta_to_usage_fraction(*new_gfx, *old_gfx, elapsed_ns).unwrap_or_default(),
            ..Default::default()
        },
        (
            GpuDriverStats::XeStats {
                gfx_cycles: new_gfx,
                gfx_total_cycles: new_gfx_total,
                compute_cycles: new_compute,
                compute_total_cycles: new_compute_total,
                video_cycles: new_video,
                video_total_cycles: new_video_total,
                ..
            },
            GpuDriverStats::XeStats {
                gfx_cycles: old_gfx,
                gfx_total_cycles: old_gfx_total,
                compute_cycles: old_compute,
                compute_total_cycles: old_compute_total,
                video_cycles: old_video,
                video_total_cycles: old_video_total,
                ..
            },
        ) => {
            // Engine utilization is delta(busy_cycles) / delta(total_cycles).
            // Total-cycle counters are timing references and must not be summed across clients.
            let video = cycles_delta_to_usage_fraction(
                *new_video,
                *old_video,
                *new_video_total,
                *old_video_total,
            )
            .unwrap_or_default();
            EngineFractions {
                render: cycles_delta_to_usage_fraction(
                    *new_gfx,
                    *old_gfx,
                    *new_gfx_total,
                    *old_gfx_total,
                )
                .unwrap_or_default(),
                compute: cycles_delta_to_usage_fraction(
                    *new_compute,
                    *old_compute,
                    *new_compute_total,
                    *old_compute_total,
                )
                .unwrap_or_default(),
                // Resources treats Intel Xe media engines as combined encode/decode.
                enc: video,
                dec: video,
            }
        }
        _ => return None,
    })
}

/// Aggregates client snapshots across processes or GPUs, counting each client once
/// for both utilization and memory.
#[derive(Default)]
pub struct GpuUsageAccumulator {
    seen: HashSet<(GpuIdentifier, GpuClientId)>,
    engines: BTreeMap<GpuIdentifier, EngineFractions>,
    mem_bytes: u64,
}

impl GpuUsageAccumulator {
    pub fn add(&mut self, gpu: GpuIdentifier, new: &GpuClientSnapshots, old: &GpuClientSnapshots) {
        for (id, sample) in &new.clients {
            self.add_client(gpu, *id, sample, old.clients.get(id));
        }
    }

    pub fn add_client(
        &mut self,
        gpu: GpuIdentifier,
        id: GpuClientId,
        sample: &GpuClientSnapshot,
        previous: Option<&GpuClientSnapshot>,
    ) {
        if !self.seen.insert((gpu, id)) {
            return; // Shared file descriptors are reported by several processes.
        }
        if let Some(mem) = sample.driver_stats.mem() {
            self.mem_bytes = self.mem_bytes.saturating_add(mem);
        }
        if let Some(fractions) = client_fractions(sample, previous) {
            self.engines.entry(gpu).or_default().add_assign(fractions);
        }
    }

    #[must_use]
    pub fn fractions(&self) -> GpuFractions {
        let mut result = GpuFractions::default();
        for engines in self.engines.values() {
            let gpu_fractions = engines.into_gpu_fractions();
            result.gfx += gpu_fractions.gfx;
            result.enc += gpu_fractions.enc;
            result.dec += gpu_fractions.dec;
        }
        result
    }

    #[must_use]
    pub fn mem_bytes(&self) -> u64 {
        self.mem_bytes
    }

    #[must_use]
    pub fn summary(&self) -> GpuUsageSummary {
        GpuUsageSummary {
            fractions: self.fractions().clamped(),
            mem_bytes: self.mem_bytes,
        }
    }
}

/// Raw driver statistics: cumulative counters and instantaneous gauges.
#[derive(Debug, Copy, Clone, Hash, PartialEq, Eq, Serialize, Deserialize, PartialOrd, Ord)]
pub enum GpuDriverStats {
    AmdgpuStats {
        gfx_ns: u64,
        enc_ns: u64,
        dec_ns: u64,
        mem_bytes: u64,
        vram_bytes: Option<u64>,
    },
    I915Stats {
        gfx_ns: u64,
        video_ns: u64,
        mem_bytes: u64,
        vram_bytes: Option<u64>,
    },
    NvidiaStats {
        gfx_percentage: IntegerPercentage,
        enc_percentage: IntegerPercentage,
        dec_percentage: IntegerPercentage,
        mem_bytes: u64,
    },
    V3dStats {
        gfx_ns: u64,
        mem_bytes: u64,
    },
    XeStats {
        gfx_cycles: u64,
        gfx_total_cycles: u64,
        compute_cycles: u64,
        compute_total_cycles: u64,
        video_cycles: u64,
        video_total_cycles: u64,
        mem_bytes: u64,
        vram_bytes: Option<u64>,
    },
}

impl GpuDriverStats {
    #[must_use]
    pub fn mem(&self) -> Option<u64> {
        match self {
            Self::AmdgpuStats { mem_bytes, .. }
            | Self::NvidiaStats { mem_bytes, .. }
            | Self::V3dStats { mem_bytes, .. }
            | Self::XeStats { mem_bytes, .. }
            | Self::I915Stats { mem_bytes, .. } => Some(*mem_bytes),
        }
    }

    /// Device-local VRAM bytes when the driver reports dedicated VRAM regions
    /// (`local*` on i915, `vram*` on xe/amdgpu, or NVML VRAM). `None` on
    /// integrated/UMA GPUs that only expose host/shared memory regions.
    #[must_use]
    pub fn vram(&self) -> Option<u64> {
        match self {
            Self::AmdgpuStats { vram_bytes, .. }
            | Self::I915Stats { vram_bytes, .. }
            | Self::XeStats { vram_bytes, .. } => *vram_bytes,
            Self::NvidiaStats { mem_bytes, .. } => Some(*mem_bytes),
            Self::V3dStats { .. } => None,
        }
    }

    /// Keep busy counters monotonic within one client, without mixing clock samples.
    fn retain_busy_high_water(&mut self, old: &Self) {
        match (self, old) {
            (
                Self::AmdgpuStats {
                    gfx_ns,
                    enc_ns,
                    dec_ns,
                    ..
                },
                Self::AmdgpuStats {
                    gfx_ns: old_gfx,
                    enc_ns: old_enc,
                    dec_ns: old_dec,
                    ..
                },
            ) => {
                *gfx_ns = (*gfx_ns).max(*old_gfx);
                *enc_ns = (*enc_ns).max(*old_enc);
                *dec_ns = (*dec_ns).max(*old_dec);
            }
            (
                Self::I915Stats {
                    gfx_ns, video_ns, ..
                },
                Self::I915Stats {
                    gfx_ns: old_gfx,
                    video_ns: old_video,
                    ..
                },
            ) => {
                *gfx_ns = (*gfx_ns).max(*old_gfx);
                *video_ns = (*video_ns).max(*old_video);
            }
            (
                Self::V3dStats { gfx_ns, .. },
                Self::V3dStats {
                    gfx_ns: old_gfx, ..
                },
            ) => {
                *gfx_ns = (*gfx_ns).max(*old_gfx);
            }
            (
                Self::XeStats {
                    gfx_cycles,
                    gfx_total_cycles,
                    compute_cycles,
                    compute_total_cycles,
                    video_cycles,
                    video_total_cycles,
                    ..
                },
                Self::XeStats {
                    gfx_cycles: old_gfx,
                    gfx_total_cycles: old_gfx_total,
                    compute_cycles: old_compute,
                    compute_total_cycles: old_compute_total,
                    video_cycles: old_video,
                    video_total_cycles: old_video_total,
                    ..
                },
            ) => {
                if *gfx_total_cycles >= *old_gfx_total {
                    *gfx_cycles = (*gfx_cycles).max(*old_gfx);
                }
                if *compute_total_cycles >= *old_compute_total {
                    *compute_cycles = (*compute_cycles).max(*old_compute);
                }
                if *video_total_cycles >= *old_video_total {
                    *video_cycles = (*video_cycles).max(*old_video);
                }
            }
            _ => {}
        }
    }

    fn combine_media_engines(&mut self) {
        if let Self::AmdgpuStats { enc_ns, dec_ns, .. } = self {
            let combined = (*enc_ns).max(*dec_ns);
            *enc_ns = combined;
            *dec_ns = combined;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MS: u64 = 1_000_000;

    fn xe(render: u64, compute: u64, total: u64) -> GpuDriverStats {
        GpuDriverStats::XeStats {
            gfx_cycles: render,
            gfx_total_cycles: total,
            compute_cycles: compute,
            compute_total_cycles: total,
            video_cycles: 0,
            video_total_cycles: total,
            mem_bytes: 0,
            vram_bytes: None,
        }
    }

    fn samples(rows: &[(u64, GpuDriverStats)], timestamp_ms: u64) -> GpuClientSnapshots {
        GpuClientSnapshots {
            clients: rows
                .iter()
                .map(|(id, driver_stats)| {
                    (
                        GpuClientId::Drm(*id),
                        GpuClientSnapshot {
                            driver_stats: *driver_stats,
                            timestamp_ns: timestamp_ms * MS,
                        },
                    )
                })
                .collect(),
        }
    }

    fn assert_fraction(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() < 0.00001,
            "{actual} != {expected}"
        );
    }

    #[test]
    fn active_client_survives_idle_clients() {
        let old = samples(
            &[
                (263, xe(0, 0, 1_526_476_827_990)),
                (265, xe(0, 0, 1_526_476_833_406)),
                (266, xe(1_567_766_235, 0, 1_526_476_837_237)),
                (267, xe(1_379, 0, 1_526_476_850_747)),
            ],
            0,
        );
        let new = samples(
            &[
                (263, xe(0, 0, 1_526_515_372_448)),
                (265, xe(0, 0, 1_526_515_378_162)),
                (266, xe(1_585_206_254, 0, 1_526_515_381_674)),
                (267, xe(1_379, 0, 1_526_515_395_868)),
            ],
            2007,
        );
        assert_fraction(new.fractions(&old).gfx, 17_440_019.0 / 38_544_437.0);
    }

    #[test]
    fn vram_usage_separates_discrete_vram_from_host_memory_and_falls_back_on_igpu() {
        let discrete = samples(
            &[
                (
                    1,
                    GpuDriverStats::I915Stats {
                        gfx_ns: 0,
                        video_ns: 0,
                        mem_bytes: 200,
                        vram_bytes: Some(128),
                    },
                ),
                (
                    2,
                    GpuDriverStats::I915Stats {
                        gfx_ns: 0,
                        video_ns: 0,
                        mem_bytes: 100,
                        vram_bytes: Some(64),
                    },
                ),
            ],
            1000,
        );
        assert_eq!(discrete.mem(), Some(300));
        assert_eq!(discrete.vram_usage(), 192);

        let integrated = samples(
            &[(
                1,
                GpuDriverStats::I915Stats {
                    gfx_ns: 0,
                    video_ns: 0,
                    mem_bytes: 256,
                    vram_bytes: None,
                },
            )],
            1000,
        );
        assert_eq!(integrated.mem(), Some(256));
        assert_eq!(integrated.vram_usage(), 256);
    }

    #[test]
    fn independent_clients_add_usage_without_adding_clock_denominators() {
        let old = samples(
            &[
                (1, xe(1000, 0, 1000)),
                (2, xe(0, 0, 1000)),
                (3, xe(0, 0, 1000)),
            ],
            0,
        );
        let new = samples(
            &[
                (1, xe(1060, 0, 1100)),
                (2, xe(20, 0, 1100)),
                (3, xe(0, 0, 1100)),
            ],
            1000,
        );
        assert_fraction(new.fractions(&old).gfx, 0.8);
    }

    #[test]
    fn duplicates_across_processes_count_once_and_gpu_ids_remain_distinct() {
        let old = samples(&[(1, xe(0, 0, 100))], 0);
        let new = samples(&[(1, xe(60, 0, 200))], 1000);
        let mut usage = GpuUsageAccumulator::default();
        usage.add(GpuIdentifier::Enumerator(0), &new, &old);
        usage.add(GpuIdentifier::Enumerator(0), &new, &old);
        assert_fraction(usage.fractions().gfx, 0.6);
        usage.add(GpuIdentifier::Enumerator(1), &new, &old);
        assert_fraction(usage.fractions().gfx, 1.2);
    }

    #[test]
    fn render_and_compute_are_combined_after_client_aggregation() {
        let old_a = samples(&[(1, xe(0, 0, 100))], 0);
        let new_a = samples(&[(1, xe(60, 0, 200))], 1000);
        let old_b = samples(&[(2, xe(0, 0, 100))], 0);
        let new_b = samples(&[(2, xe(0, 60, 200))], 1000);
        let mut usage = GpuUsageAccumulator::default();
        usage.add(GpuIdentifier::default(), &new_a, &old_a);
        usage.add(GpuIdentifier::default(), &new_b, &old_b);
        assert_fraction(usage.fractions().gfx, 0.6);
    }

    #[test]
    fn client_turnover_does_not_create_spikes_or_hide_surviving_load() {
        let old = samples(&[(1, xe(10000, 0, 100)), (2, xe(100, 0, 100))], 0);
        let new = samples(&[(2, xe(180, 0, 200)), (3, xe(9000, 0, 200))], 1000);
        assert_fraction(new.fractions(&old).gfx, 0.8);
    }

    #[test]
    fn busy_counter_regression_does_not_double_count_recovery() {
        let old = samples(&[(1, xe(100, 0, 1000))], 0);
        let mut regressed = samples(&[(1, xe(90, 0, 1100))], 1000);
        regressed.retain_busy_high_water(&old);
        assert_fraction(regressed.fractions(&old).gfx, 0.0);
        let mut recovered = samples(&[(1, xe(110, 0, 1200))], 2000);
        recovered.retain_busy_high_water(&regressed);
        assert_fraction(recovered.fractions(&regressed).gfx, 0.1);
    }

    #[test]
    fn gpu_clock_reset_starts_a_new_baseline() {
        let old = samples(&[(1, xe(1000, 0, 2000))], 0);
        let mut reset = samples(&[(1, xe(10, 0, 100))], 1000);
        reset.retain_busy_high_water(&old);
        assert_fraction(reset.fractions(&old).gfx, 0.0);
        let mut next = samples(&[(1, xe(60, 0, 200))], 2000);
        next.retain_busy_high_water(&reset);
        assert_fraction(next.fractions(&reset).gfx, 0.5);
    }

    #[test]
    fn ns_clients_keep_separate_lifetimes_and_sampling_intervals() {
        let stats = |n| GpuDriverStats::I915Stats {
            gfx_ns: n,
            video_ns: 0,
            mem_bytes: 0,
            vram_bytes: None,
        };
        let old = samples(
            &[(1, stats(100_000_000_000)), (2, stats(10_000_000_000))],
            1000,
        );
        let new = samples(
            &[(1, stats(100_020_000_000)), (2, stats(10_800_000_000))],
            2000,
        );
        assert_fraction(new.fractions(&old).gfx, 0.82);
    }

    #[test]
    fn nvidia_and_v3d_fractions_and_equal_timestamp_gauge_work() {
        let nv_old = GpuClientSnapshots {
            clients: BTreeMap::from([(
                GpuClientId::Process(42),
                GpuClientSnapshot {
                    driver_stats: GpuDriverStats::NvidiaStats {
                        gfx_percentage: IntegerPercentage::try_new(10).unwrap(),
                        enc_percentage: IntegerPercentage::try_new(20).unwrap(),
                        dec_percentage: IntegerPercentage::try_new(30).unwrap(),
                        mem_bytes: 1024,
                    },
                    timestamp_ns: 1000 * MS,
                },
            )]),
        };
        let nv_new = GpuClientSnapshots {
            clients: BTreeMap::from([(
                GpuClientId::Process(42),
                GpuClientSnapshot {
                    driver_stats: GpuDriverStats::NvidiaStats {
                        gfx_percentage: IntegerPercentage::try_new(45).unwrap(),
                        enc_percentage: IntegerPercentage::try_new(15).unwrap(),
                        dec_percentage: IntegerPercentage::try_new(60).unwrap(),
                        mem_bytes: 2048,
                    },
                    timestamp_ns: 1000 * MS,
                },
            )]),
        };
        let nv_fracs = nv_new.fractions(&nv_old);
        assert_fraction(nv_fracs.gfx, 0.45);
        assert_fraction(nv_fracs.enc, 0.15);
        assert_fraction(nv_fracs.dec, 0.60);

        let v3d_old = samples(
            &[(
                1,
                GpuDriverStats::V3dStats {
                    gfx_ns: 100_000_000,
                    mem_bytes: 4096,
                },
            )],
            1000,
        );
        let v3d_new = samples(
            &[(
                1,
                GpuDriverStats::V3dStats {
                    gfx_ns: 500_000_000,
                    mem_bytes: 8192,
                },
            )],
            2000,
        );
        assert_fraction(v3d_new.fractions(&v3d_old).gfx, 0.4);
    }

    #[test]
    fn duplicate_observations_keep_the_first_complete_sample() {
        let mut snapshots = GpuClientSnapshots::default();
        snapshots.insert_client(GpuClientId::Drm(7), xe(100, 0, 1000));
        let first_timestamp = snapshots.clients[&GpuClientId::Drm(7)].timestamp_ns;
        snapshots.insert_client(GpuClientId::Drm(7), xe(200, 0, 2000));
        let sample = &snapshots.clients[&GpuClientId::Drm(7)];
        assert_eq!(sample.driver_stats, xe(100, 0, 1000));
        assert_eq!(sample.timestamp_ns, first_timestamp);
    }

    #[test]
    fn first_tick_nvidia_gauge_reports_immediately_while_new_drm_client_is_zero() {
        let empty = GpuClientSnapshots::default();
        let nv_snap = GpuClientSnapshot {
            driver_stats: GpuDriverStats::NvidiaStats {
                gfx_percentage: IntegerPercentage::try_new(80).unwrap(),
                enc_percentage: IntegerPercentage::try_new(25).unwrap(),
                dec_percentage: IntegerPercentage::try_new(50).unwrap(),
                mem_bytes: 4096,
            },
            timestamp_ns: 1000 * MS,
        };
        let nv_new = GpuClientSnapshots {
            clients: BTreeMap::from([(GpuClientId::Process(42), nv_snap)]),
        };
        let nv_fracs = nv_new.fractions(&empty);
        assert_fraction(nv_fracs.gfx, 0.80);
        assert_fraction(nv_fracs.enc, 0.25);
        assert_fraction(nv_fracs.dec, 0.50);

        let drm_new = samples(&[(7, xe(500, 0, 1000))], 1000);
        let drm_fracs = drm_new.fractions(&empty);
        assert_fraction(drm_fracs.gfx, 0.0);
        assert_fraction(drm_fracs.enc, 0.0);
        assert_fraction(drm_fracs.dec, 0.0);

        let mut acc = GpuUsageAccumulator::default();
        acc.add(GpuIdentifier::Enumerator(0), &nv_new, &empty);
        acc.add(GpuIdentifier::Enumerator(1), &drm_new, &empty);
        let acc_fracs = acc.fractions();
        assert_fraction(acc_fracs.gfx, 0.80);
        assert_fraction(acc_fracs.enc, 0.25);
        assert_fraction(acc_fracs.dec, 0.50);
        assert_eq!(acc.mem_bytes(), 4096);

        let mut direct_acc = GpuUsageAccumulator::default();
        direct_acc.add_client(
            GpuIdentifier::Enumerator(0),
            GpuClientId::Process(42),
            &nv_snap,
            None,
        );
        direct_acc.add_client(
            GpuIdentifier::Enumerator(1),
            GpuClientId::Drm(7),
            &drm_new.clients[&GpuClientId::Drm(7)],
            None,
        );
        let direct_fracs = direct_acc.fractions();
        assert_fraction(direct_fracs.gfx, 0.80);
        assert_fraction(direct_fracs.enc, 0.25);
        assert_fraction(direct_fracs.dec, 0.50);
    }
}
