// SPDX-License-Identifier: Apache-2.0

use kestrel_backend_abi::{KESTREL_ERR_INVALID_ARG, KestrelStatus};

/// Metadata shared by full-precision and quantized paged attention.
/// A missing query-length vector denotes one decode token per sequence.
pub(crate) struct PagedBatch {
    seq_lens: Vec<u32>,
    query_lens: Option<Vec<u32>>,
    pub(crate) max_blocks: usize,
    pub(crate) table: Vec<i32>,
}

impl PagedBatch {
    pub(crate) fn read(
        table: &crate::view::ViewRef,
        seq: &crate::view::ViewRef,
        query: Option<&crate::view::ViewRef>,
        tokens: u64,
        block_size: u64,
        blocks: u64,
    ) -> Result<Self, KestrelStatus> {
        let n = seq.shape()[0];
        if table.shape()[0] != n || query.is_some_and(|v| v.rank() != 1 || v.shape()[0] != n) {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let max_blocks = usize::try_from(table.shape()[1]).map_err(|_| KESTREL_ERR_INVALID_ARG)?;
        let seq_lens = seq.read_u32()?;
        if seq_lens.len() as u64 != n {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let query_lens = query.map(crate::view::ViewRef::read_u32).transpose()?;
        let batch = Self {
            seq_lens,
            query_lens,
            max_blocks,
            table: table.read_i32()?,
        };
        batch.validate(tokens, block_size, blocks)?;
        Ok(batch)
    }

    fn validate(&self, tokens: u64, block_size: u64, num_blocks: u64) -> Result<(), KestrelStatus> {
        let count = self.seq_lens.len();
        let expected = count
            .checked_mul(self.max_blocks)
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        if block_size == 0
            || self.table.len() != expected
            || self.query_lens.as_ref().is_some_and(|v| v.len() != count)
        {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        let capacity = u64::try_from(self.max_blocks)
            .ok()
            .and_then(|n| n.checked_mul(block_size))
            .ok_or(KESTREL_ERR_INVALID_ARG)?;
        let mut total = 0u64;
        for (seq, &len) in self.seq_lens.iter().enumerate() {
            let length = u64::from(len);
            let query = self.query_count(seq);
            if length < query || length > capacity {
                return Err(KESTREL_ERR_INVALID_ARG);
            }
            total = total.checked_add(query).ok_or(KESTREL_ERR_INVALID_ARG)?;
            let start = seq * self.max_blocks;
            let needed = usize::try_from(length.div_ceil(block_size))
                .map_err(|_| KESTREL_ERR_INVALID_ARG)?;
            for &id in &self.table[start..start + needed] {
                if id < 0 || id as u64 >= num_blocks {
                    return Err(KESTREL_ERR_INVALID_ARG);
                }
            }
        }
        if total != tokens {
            return Err(KESTREL_ERR_INVALID_ARG);
        }
        Ok(())
    }

    fn query_count(&self, seq: usize) -> u64 {
        self.query_lens
            .as_ref()
            .map_or(1, |lens| u64::from(lens[seq]))
    }

    pub(crate) fn for_each_token(
        &self,
        mut visit: impl FnMut(usize, usize, u64, u64) -> Result<(), KestrelStatus>,
    ) -> Result<(), KestrelStatus> {
        let mut token = 0;
        for (seq, &len) in self.seq_lens.iter().enumerate() {
            let length = u64::from(len);
            for position in length - self.query_count(seq)..length {
                visit(seq * self.max_blocks, token, position, length)?;
                token += 1;
            }
        }
        Ok(())
    }
}
