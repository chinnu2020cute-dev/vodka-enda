//! Replacement shaders of VODKA's that this program carries itself, for Radeon cards.
//!
//! These thirteen read a ray query's committed hit (its instance, geometry, primitive, front face, barycentrics)
//! before they know that there is one. DXR leaves that undefined, and on RDNA 4 it can end the device: on an RX 9070 XT 14 of
//! 100 world loads were lost with the stock shaders, none of 100 with two of them guarded (LiquidChrist, on
//! skuza-oss/vodka #3699). Ours (`shaders/replace`) are VODKA v0.7.7's with each such read behind the hit test; the
//! values were only used on a hit, so the picture is the same. The thirteenth, `02737aba304c298a`
//! (ComputeClosestDepth, its front face), is upstream VODKA v0.8.x's, guarded there.
//!
//! They are built in because the launcher keeps the `shader-replace` folder as VODKA's latest release has it. On
//! another card, or with `LARP_GUARDED_SHADERS=0`, the folder's are used (`larp_gpu::shader_replace`).

use larp_hle::modules::d3d12x::shader_replace;

// GUARDED, STRAND_SIM, and RDNA_OPT: (`<hash>.<stage>`, the container, its `.views`), made by build.rs.
include!(concat!(env!("OUT_DIR"), "/guarded.rs"));

fn built_in_all_for(wide_shadow_tiles: bool) -> Vec<(&'static str, &'static [u8], &'static str)> {
    GUARDED
        .iter()
        .map(|&entry| {
            if wide_shadow_tiles && entry.0 == A1B20BC4_WIDE.0 {
                A1B20BC4_WIDE
            } else {
                entry
            }
        })
        .chain(STRAND_SIM.iter().copied())
        .chain(RDNA_OPT.iter().copied())
        .collect()
}

/// Opens the replacement shaders: the folder first (to detect the shadow
/// tile-list ABI), then the matching built-in shaders.
pub fn open() -> anyhow::Result<()> {
    shader_replace::open().map_err(anyhow::Error::msg)?;
    let wide = larp_shader::emit::wide_shadow_tiles_on();
    larp_ultrawide::set_wide_tiles_handled(wide);
    shader_replace::built_in(&built_in_all_for(wide));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_built_in_replacement_is_usable() {
        assert_eq!(GUARDED.len(), 13);
        assert_eq!(STRAND_SIM.len(), 4);
        assert_eq!(RDNA_OPT.len(), 11);
        let narrow = built_in_all_for(false);
        let wide = built_in_all_for(true);
        assert_eq!(narrow.len(), 28);
        assert_eq!(wide.len(), 28);
        assert_eq!(shader_replace::built_in(&wide), wide.len());

        let has_const = |name: &str, dxil: &[u8], target: i32| {
            let c = larp_shader::Container::parse(dxil).unwrap_or_else(|e| panic!("{name}: {e}"));
            assert!(c.part(larp_shader::FourCC::PSV0).is_some(), "{name}: missing PSV0");
            let p = larp_shader::DxilProgram::parse(
                c.part(larp_shader::FourCC::DXIL).unwrap_or_else(|| panic!("{name}: missing DXIL")).data,
            )
            .unwrap_or_else(|e| panic!("{name}: {e}"));
            larp_shader::dxil::bitcode_has_i32_const(p.bitcode, target)
                .unwrap_or_else(|e| panic!("{name}: {e}"))
        };
        for &(name, dxil, _) in &wide {
            let _ = has_const(name, dxil, 8176);
        }
        let a1_narrow = narrow.iter().find(|e| e.0 == A1B20BC4_WIDE.0).unwrap().1;
        let a1_wide = wide.iter().find(|e| e.0 == A1B20BC4_WIDE.0).unwrap().1;
        assert!(!has_const("a1b20bc47e3c9597.narrow", a1_narrow, 8176));
        assert!(has_const("a1b20bc47e3c9597.wide", a1_wide, 8176));
    }

    /// What only a committed triangle has (`CommittedRayT` is the ray's end without one).
    const HIT_ONLY: [&str; 8] = [
        "CommittedInstance", "CommittedGeometryIndex", "CommittedPrimitiveIndex", "CommittedTriangle",
        "CommittedObjectRay", "CommittedObjectToWorld", "CommittedWorldToObject", "CommittedInstanceContribution",
    ];

    #[test]
    fn hit_data_is_read_only_behind_the_hit_test() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../shaders/replace");
        for (name, _, _) in GUARDED {
            let text = std::fs::read_to_string(dir.join(format!("{name}.hlsl"))).unwrap();
            let lines: Vec<&str> = text.lines().map(str::trim).collect();
            let reads = |l: &str| !l.starts_with("//") && HIT_ONLY.iter().any(|g| l.contains(&format!(".{g}")));
            let mut found = 0;
            for (n, _) in lines.iter().enumerate().filter(|(_, l)| reads(l)) {
                let before = lines[..n].iter().rposition(|l| !reads(l)).unwrap();
                assert_eq!(lines[before], "{", "{name}:{}", n + 1);
                assert!(lines[before - 1].starts_with("[branch] if ("), "{name}:{}", n + 1);
                found += 1;
            }
            assert!(found > 0, "{name}");
        }
    }
}
