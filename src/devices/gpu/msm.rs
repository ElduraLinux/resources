use anyhow::{Context, Result, bail};
use process_data::gpu_usage::GpuIdentifier;

use std::path::{Path, PathBuf};

use crate::{devices::pci::Device, utils::read_parsed};

pub const DRIVER_NAMES: &[&str] = &["msm", "msm_drm", "msm_dpu"];

use super::GpuImpl;

#[derive(Debug, Clone, Default)]

pub struct MsmGpu {
    pub device: Option<&'static Device>,
    pub gpu_identifier: GpuIdentifier,
    pub driver: String,
    sysfs_path: PathBuf,
    first_hwmon_path: Option<PathBuf>,
}

impl MsmGpu {
    pub const fn new(
        device: Option<&'static Device>,
        gpu_identifier: GpuIdentifier,
        driver: String,
        sysfs_path: PathBuf,
        first_hwmon_path: Option<PathBuf>,
    ) -> Self {
        Self {
            device,
            gpu_identifier,
            driver,
            sysfs_path,
            first_hwmon_path,
        }
    }
}

impl GpuImpl for MsmGpu {
    fn device(&self) -> Option<&'static Device> {
        self.device
    }

    fn gpu_identifier(&self) -> GpuIdentifier {
        self.gpu_identifier
    }

    fn driver(&self) -> &str {
        &self.driver
    }

    fn sysfs_path(&self) -> &Path {
        &self.sysfs_path
    }

    fn first_hwmon(&self) -> Option<&Path> {
        self.first_hwmon_path.as_deref()
    }

    fn name(&self) -> Result<String> {
        self.drm_name().or_else(|_| Ok("Qualcomm Adreno".into()))
    }

    fn usage(&self) -> Result<f64> {
        self.drm_usage().map(|usage| usage as f64 / 100.0)
    }

    fn encode_usage(&self) -> Result<f64> {
        bail!("encode usage not implemented for MSM")
    }

    fn decode_usage(&self) -> Result<f64> {
        bail!("decode usage not implemented for MSM")
    }

    fn combined_media_engine(&self) -> Result<bool> {
        bail!("no MSM media engine statistics")
    }

    fn used_vram(&self) -> Result<u64> {
        self.drm_used_vram().map(|usage| usage as u64)
    }

    fn total_vram(&self) -> Result<u64> {
        self.drm_total_vram().map(|usage| usage as u64)
    }

    fn temperature(&self) -> Result<f64> {
        use std::sync::LazyLock;

        if let Ok(temperature) = self.hwmon_temperature() {
            return Ok(temperature);
        }

        static TEMPERATURE_PATHS: LazyLock<Vec<PathBuf>> = LazyLock::new(|| {
            let regex = lazy_regex::lazy_regex!(r"^gpu_[0-9]+_[0-9]+_thermal$");

            glob::glob("/sys/class/hwmon/hwmon*")
                .unwrap()
                .flatten()
                .filter(|path| {
                    read_parsed::<String>(path.join("name"))
                        .is_ok_and(|name| regex.is_match(name.trim()))
                })
                .map(|path| path.join("temp1_input"))
                .filter(|path| path.is_file())
                .collect()
        });

        TEMPERATURE_PATHS
            .iter()
            .filter_map(|path| read_parsed::<f64>(path).ok())
            .reduce(f64::max)
            .map(|temperature| temperature / 1000.0)
            .context("no MSM GPU temperature sensor found")
    }

    fn power_usage(&self) -> Result<f64> {
        self.hwmon_power_usage()
    }

    fn core_frequency(&self) -> Result<f64> {
        fn read_unique_frequency(pattern: &str) -> Result<f64> {
            let mut candidates = glob::glob(pattern)?.flatten();
            let path = candidates.next().context("no devfreq device found")?;

            if candidates.next().is_some() {
                bail!("multiple matching devfreq devices");
            }

            read_parsed::<f64>(path)
        }

        self.hwmon_core_frequency()
            .or_else(|_| {
                read_unique_frequency(&format!(
                    "{}/device/devfreq/*/cur_freq",
                    self.sysfs_path().display()
                ))
            })
            .or_else(|_| read_unique_frequency("/sys/class/devfreq/*.gpu/cur_freq"))
    }

    fn vram_frequency(&self) -> Result<f64> {
        self.hwmon_vram_frequency()
    }

    fn power_cap(&self) -> Result<f64> {
        self.hwmon_power_cap()
    }

    fn power_cap_max(&self) -> Result<f64> {
        self.hwmon_power_cap_max()
    }
}
