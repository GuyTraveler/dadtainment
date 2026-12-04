//! numpy's `np.random.default_rng(seed).choice(n, size, replace=False)`
//! (SeedSequence -> PCG64 -> Floyd's algorithm + shuffle), so the
//! calibration samples are the frames the Python pipeline picked.

const MASK: u64 = 0xFFFF_FFFF;

/// SeedSequence(seed).generate_state(4, np.uint64), seed < 2^32.
fn seed_state(seed: u32) -> [u64; 4] {
    const INIT_A: u32 = 0x43b0_d7e5;
    const MULT_A: u32 = 0x931e_8875;
    const INIT_B: u32 = 0x8b51_f9dd;
    const MULT_B: u32 = 0x58f3_8ded;
    const MIX_L: u32 = 0xca01_f9dd;
    const MIX_R: u32 = 0x4973_f715;
    let mut hc = INIT_A;
    let mut hashmix = |v: u32| -> u32 {
        let mut v = v ^ hc;
        hc = hc.wrapping_mul(MULT_A);
        v = v.wrapping_mul(hc);
        v ^ (v >> 16)
    };
    let mix = |x: u32, y: u32| -> u32 {
        let r = MIX_L.wrapping_mul(x).wrapping_sub(MIX_R.wrapping_mul(y));
        r ^ (r >> 16)
    };
    let entropy = [seed];
    let mut pool = [0u32; 4];
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hashmix(entropy.get(i).copied().unwrap_or(0));
    }
    for src in 0..4 {
        for dst in 0..4 {
            if src != dst {
                let h = hashmix(pool[src]);
                pool[dst] = mix(pool[dst], h);
            }
        }
    }
    let mut hb = INIT_B;
    let mut words = [0u32; 8];
    for (i, w) in words.iter_mut().enumerate() {
        let mut v = pool[i % 4] ^ hb;
        hb = hb.wrapping_mul(MULT_B);
        v = v.wrapping_mul(hb);
        *w = v ^ (v >> 16);
    }
    std::array::from_fn(|i| words[2 * i] as u64 | ((words[2 * i + 1] as u64) << 32))
}

pub struct Pcg64 {
    state: u128,
    inc: u128,
    pending: Option<u32>,
}

const MULT: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

impl Pcg64 {
    /// np.random.default_rng(seed)'s bit generator.
    pub fn new(seed: u32) -> Pcg64 {
        let s = seed_state(seed);
        let initstate = ((s[0] as u128) << 64) | s[1] as u128;
        let initseq = ((s[2] as u128) << 64) | s[3] as u128;
        let mut p = Pcg64 {
            state: 0,
            inc: (initseq << 1) | 1,
            pending: None,
        };
        p.step();
        p.state = p.state.wrapping_add(initstate);
        p.step();
        p
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(MULT).wrapping_add(self.inc);
    }

    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let s = self.state;
        let x = ((s >> 64) as u64) ^ (s as u64);
        x.rotate_right((s >> 122) as u32)
    }

    fn next_u32(&mut self) -> u32 {
        if let Some(v) = self.pending.take() {
            return v;
        }
        let n = self.next_u64();
        self.pending = Some((n >> 32) as u32);
        (n & MASK) as u32
    }

    /// random_bounded_uint64(0, rng) (Lemire's method for 32-bit ranges).
    fn bounded(&mut self, rng: u64) -> u64 {
        if rng == 0 {
            return 0;
        }
        if rng <= MASK {
            if rng == MASK {
                return self.next_u32() as u64;
            }
            let excl = rng + 1;
            let mut m = self.next_u32() as u64 * excl;
            let mut left = m & MASK;
            if left < excl {
                let threshold = (MASK - rng) % excl;
                while left < threshold {
                    m = self.next_u32() as u64 * excl;
                    left = m & MASK;
                }
            }
            return m >> 32;
        }
        // 64-bit ranges (not reached by recording sizes).
        let excl = rng.wrapping_add(1);
        if excl == 0 {
            return self.next_u64();
        }
        let mut m = self.next_u64() as u128 * excl as u128;
        let mut left = m as u64;
        if left < excl {
            let threshold = (u64::MAX - rng) % excl;
            while left < threshold {
                m = self.next_u64() as u128 * excl as u128;
                left = m as u64;
            }
        }
        (m >> 64) as u64
    }

    fn shuffle(&mut self, data: &mut [i64], first: usize) {
        for i in (first..data.len()).rev() {
            let j = self.bounded(i as u64) as usize;
            data.swap(i, j);
        }
    }

    /// Generator.choice(pop, size, replace=False) (shuffle=True).
    pub fn choice(&mut self, pop: usize, size: usize) -> Vec<usize> {
        assert!(size <= pop);
        if pop > 10000 && size > pop / 50 {
            let mut idx: Vec<i64> = (0..pop as i64).collect();
            let first = (pop - size).max(1);
            for i in (first..pop).rev() {
                let j = self.bounded(i as u64) as usize;
                idx.swap(i, j);
            }
            return idx[pop - size..].iter().map(|&v| v as usize).collect();
        }
        // Floyd's algorithm with numpy's open-addressing hash set.
        // _gen_mask(1.2 * size): all ones up to its highest bit.
        let mut mask = (1.2 * size as f64) as usize;
        for s in [1, 2, 4, 8, 16, 32] {
            mask |= mask >> s;
        }
        let mut set = vec![-1i64; mask + 1];
        let mut out = vec![0i64; size];
        for j in pop - size..pop {
            let val = self.bounded(j as u64) as i64;
            let mut loc = val as usize & mask;
            while set[loc] != -1 && set[loc] != val {
                loc = (loc + 1) & mask;
            }
            if set[loc] == -1 {
                set[loc] = val;
                out[j - pop + size] = val;
            } else {
                let mut loc = j & mask;
                while set[loc] != -1 {
                    loc = (loc + 1) & mask;
                }
                set[loc] = j as i64;
                out[j - pop + size] = j as i64;
            }
        }
        self.shuffle(&mut out, 1);
        out.into_iter().map(|v| v as usize).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_what_numpy_picks() {
        // np.random.default_rng(0).choice(n, size, replace=False)[:10]
        let a = Pcg64::new(0).choice(4290, 800);
        assert_eq!(
            a[..10],
            [2233, 2882, 3585, 805, 9, 30, 740, 2371, 2534, 4185]
        );
        let b = Pcg64::new(0).choice(454, 454);
        assert_eq!(b[..10], [199, 58, 278, 440, 397, 211, 175, 78, 17, 453]);
    }
}
