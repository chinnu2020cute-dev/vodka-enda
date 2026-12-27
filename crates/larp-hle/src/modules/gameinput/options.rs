//! Live values of the shared DualSense settings, kept separate from game
//! settings blocks because the title has no fields for them.

use std::sync::atomic::{AtomicU32, Ordering};

use larp_game::settings::ControllerOption;

const NONE: u32 = u32::MAX;

struct Store {
    chosen: [AtomicU32; ControllerOption::COUNT],
}

impl Store {
    const fn new() -> Self {
        Self {
            chosen: [const { AtomicU32::new(NONE) }; ControllerOption::COUNT],
        }
    }

    fn get(&self, option: ControllerOption) -> Option<f32> {
        let bits = self.chosen[option as usize].load(Ordering::Acquire);
        (bits != NONE).then(|| f32::from_bits(bits))
    }

    fn set(&self, option: ControllerOption, value: Option<f32>) {
        let bits = value.filter(|v| v.is_finite()).map_or(NONE, f32::to_bits);
        self.chosen[option as usize].store(bits, Ordering::Release);
    }
}

static OPTIONS: Store = Store::new();

pub(crate) fn chosen(option: ControllerOption) -> Option<f32> {
    OPTIONS.get(option)
}

pub(crate) fn set(option: ControllerOption, value: Option<f32>) {
    OPTIONS.set(option, value);
}

pub(crate) fn vibration_strength() -> f32 {
    combined_vibration_strength(
        chosen(ControllerOption::VibrationStrength),
        chosen(ControllerOption::HapticsBoost),
    )
}

fn combined_vibration_strength(vibration: Option<f32>, boost: Option<f32>) -> f32 {
    vibration.unwrap_or(1.0) * boost.unwrap_or(1.0)
}

// Adapted from vodka-continued's gameinput/haptics/usb.rs (GPL-3.0-or-later).
pub(super) fn level(x: f32, strength: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if strength <= 1.0 || x * strength <= 0.5 {
        return x * strength.max(0.0);
    }
    let from = 0.5 / strength;
    let part = (x - from) / (1.0 - from);
    let slope = (strength - 0.5) / 0.5;
    0.5 + 0.5 * slope * part / (1.0 + (slope - 1.0) * part)
}

pub(super) fn motors((low, high): (u16, u16), strength: f32) -> (u16, u16) {
    if strength == 1.0 {
        return (low, high);
    }
    let one = |speed: u16| (level(f32::from(speed) / 65535.0, strength) * 65535.0).round() as u16;
    (one(low), one(high))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vibration_and_boost_compose_and_default_independently() {
        assert_eq!(combined_vibration_strength(Some(0.5), Some(5.5)), 2.75);
        assert_eq!(combined_vibration_strength(Some(0.5), None), 0.5);
        assert_eq!(combined_vibration_strength(None, Some(5.5)), 5.5);
        assert_eq!(combined_vibration_strength(None, None), 1.0);
    }

    #[test]
    fn motor_curve_is_neutral_at_one_and_bends_without_clipping() {
        assert_eq!(motors((12345, 60000), 1.0), (12345, 60000));
        assert_eq!(motors((12345, 60000), 0.0), (0, 0));
        assert!((level(0.1, 2.5) - 0.25).abs() < 1e-6);
        assert!(level(0.8, 10.0) < level(0.9, 10.0));
        assert_eq!(level(1.0, 10.0), 1.0);
    }

    #[test]
    fn live_options_transition_between_override_and_following_defaults() {
        let options = Store::new();
        assert_eq!(options.get(ControllerOption::AimTrigger), None);
        options.set(ControllerOption::AimTrigger, Some(15.0));
        assert_eq!(options.get(ControllerOption::AimTrigger), Some(15.0));
        assert_eq!(options.get(ControllerOption::ShootTrigger), None);
        options.set(ControllerOption::AimTrigger, Some(f32::NAN));
        assert_eq!(options.get(ControllerOption::AimTrigger), None);
    }
}
