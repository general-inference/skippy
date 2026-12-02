use super::{GgufCompactMeta, GgufReader, GgufType, read_gguf_value_as_u32, skip_gguf_value};

#[derive(Default)]
pub(super) struct LoopLayers {
    start: Option<u32>,
    end: Option<u32>,
    count: Option<u32>,
}

impl LoopLayers {
    pub(super) fn read(
        &mut self,
        reader: &mut GgufReader,
        value_type: GgufType,
        field: &str,
    ) -> Option<()> {
        let destination = match field {
            "loop.start" => &mut self.start,
            "loop.end" => &mut self.end,
            "loop.count" => &mut self.count,
            _ => return skip_gguf_value(reader, value_type).ok(),
        };
        *destination = Some(read_gguf_value_as_u32(reader, value_type).ok()??);
        Some(())
    }

    /// Native cache slots contain the physical layers followed by additional
    /// copies of the core. DSpark feature indices use this expanded depth too.
    pub(super) fn expand(self, meta: &mut GgufCompactMeta) -> Option<()> {
        let (start, end, count) = (self.start?, self.end?, self.count?);
        if start >= end || end > meta.layer_count || count == 0 {
            return None;
        }
        let extra = (end - start).checked_mul(count - 1)?;
        let layers = meta.layer_count.checked_add(extra)?;
        if layers > 65_536 {
            return None;
        }
        expand_slots(
            &mut meta.kv_head_counts,
            meta.layer_count,
            start,
            end,
            count,
        )?;
        expand_slots(
            &mut meta.recurrent_layers,
            meta.layer_count,
            start,
            end,
            count,
        )?;
        meta.layer_count = layers;
        Some(())
    }
}

fn expand_slots<T: Clone>(
    slots: &mut Vec<T>,
    physical: u32,
    start: u32,
    end: u32,
    count: u32,
) -> Option<()> {
    if slots.is_empty() {
        return Some(());
    }
    if slots.len() != physical as usize {
        return None;
    }
    let core = slots.get(start as usize..end as usize)?.to_vec();
    for _ in 1..count {
        slots.extend_from_slice(&core);
    }
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::GgufKvCacheQuant;

    #[test]
    fn repeated_core_is_charged_and_addressable_by_the_draft() {
        let mut meta = GgufCompactMeta {
            layer_count: 24,
            embedding_size: 2304,
            kv_head_counts: vec![8; 24],
            key_length: 128,
            value_length: 128,
            ..Default::default()
        };
        let before = GgufKvCacheQuant::F16
            .kv_cache_bytes_per_token(&meta)
            .unwrap();
        LoopLayers {
            start: Some(6),
            end: Some(18),
            count: Some(3),
        }
        .expand(&mut meta)
        .unwrap();
        assert_eq!(meta.executable_layer_count(), Some(48));
        assert_eq!(meta.kv_head_counts, vec![8; 48]);
        assert_eq!(
            GgufKvCacheQuant::F16.kv_cache_bytes_per_token(&meta),
            Some(before * 2)
        );
    }

    #[test]
    fn invalid_or_incomplete_loop_metadata_is_rejected() {
        for (start, end, count) in [
            (None, Some(18), Some(3)),
            (Some(18), Some(6), Some(3)),
            (Some(6), Some(25), Some(3)),
            (Some(6), Some(18), Some(0)),
            (Some(6), Some(18), Some(u32::MAX)),
        ] {
            let mut meta = GgufCompactMeta {
                layer_count: 24,
                ..Default::default()
            };
            assert!(LoopLayers { start, end, count }.expand(&mut meta).is_none());
        }
    }
}
