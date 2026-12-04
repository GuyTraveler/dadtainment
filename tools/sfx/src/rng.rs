//! The random numbers behind the noise: a PCG64 generator (XSL-RR output)
//! seeded through the SeedSequence hash, standard normals by the ziggurat
//! method and uniforms in [0, 1) from the top 53 bits. Bit for bit the
//! stream NumPy's `default_rng(seed)` gives, so the sounds rebuild exactly.

use crate::ziggurat::{FI, INV_R, KI, R, WI};

const MULT: u128 = (2549297995355413924 << 64) + 4865540595714422341;

pub struct Rng {
    state: u128,
    inc: u128,
}

/// SeedSequence's state words for a small integer seed.
fn seed_words(seed: u32, n_words: usize) -> Vec<u32> {
    const INIT_A: u32 = 0x43b0_d7e5;
    const MULT_A: u32 = 0x931e_8875;
    const INIT_B: u32 = 0x8b51_f9dd;
    const MULT_B: u32 = 0x58f3_8ded;
    const MIX_MULT_L: u32 = 0xca01_f9dd;
    const MIX_MULT_R: u32 = 0x4973_f715;
    let mut hash_const = INIT_A;
    let mut hashmix = |v: u32| {
        let mut v = v ^ hash_const;
        hash_const = hash_const.wrapping_mul(MULT_A);
        v = v.wrapping_mul(hash_const);
        v ^ (v >> 16)
    };
    let mix = |x: u32, y: u32| {
        let r = MIX_MULT_L
            .wrapping_mul(x)
            .wrapping_sub(MIX_MULT_R.wrapping_mul(y));
        r ^ (r >> 16)
    };
    let mut pool = [0u32; 4];
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hashmix(if i == 0 { seed } else { 0 });
    }
    for src in 0..4 {
        for dst in 0..4 {
            if src != dst {
                let h = hashmix(pool[src]);
                pool[dst] = mix(pool[dst], h);
            }
        }
    }
    let mut hash_const = INIT_B;
    (0..n_words)
        .map(|i| {
            let mut v = pool[i % 4] ^ hash_const;
            hash_const = hash_const.wrapping_mul(MULT_B);
            v = v.wrapping_mul(hash_const);
            v ^ (v >> 16)
        })
        .collect()
}

impl Rng {
    pub fn new(seed: u32) -> Rng {
        let w = seed_words(seed, 8);
        let u64s: Vec<u64> = w
            .chunks(2)
            .map(|p| p[0] as u64 | (p[1] as u64) << 32)
            .collect();
        let seed = (u64s[0] as u128) << 64 | u64s[1] as u128;
        let inc = (u64s[2] as u128) << 64 | u64s[3] as u128;
        let mut r = Rng {
            state: 0,
            inc: inc << 1 | 1,
        };
        r.step();
        r.state = r.state.wrapping_add(seed);
        r.step();
        r
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(MULT).wrapping_add(self.inc);
    }

    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let s = self.state;
        ((s >> 64) as u64 ^ s as u64).rotate_right((s >> 122) as u32)
    }

    /// Uniform in [0, 1).
    pub fn random(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9007199254740992.0)
    }

    pub fn normal(&mut self) -> f64 {
        loop {
            let mut r = self.next_u64();
            let idx = (r & 0xff) as usize;
            r >>= 8;
            let sign = r & 1;
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let mut x = rabs as f64 * WI[idx];
            if sign == 1 {
                x = -x;
            }
            if rabs < KI[idx] {
                return x;
            }
            if idx == 0 {
                loop {
                    let xx = -INV_R * (-self.random()).ln_1p();
                    let yy = -(-self.random()).ln_1p();
                    if yy + yy > xx * xx {
                        return if (rabs >> 8) & 1 == 1 {
                            -(R + xx)
                        } else {
                            R + xx
                        };
                    }
                }
            }
            if (FI[idx - 1] - FI[idx]) * self.random() + FI[idx] < (-0.5 * x * x).exp() {
                return x;
            }
        }
    }

    pub fn normals(&mut self, n: usize) -> Vec<f64> {
        (0..n).map(|_| self.normal()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(f: f64) -> u64 {
        f.to_bits()
    }

    #[test]
    fn matches_the_reference_stream() {
        let mut r = Rng::new(7);
        let first = r.normals(6);
        let want = [
            0x3f5427a31c1ffc58u64,
            0x3fd31ea59a5b303e,
            0xbfd18b7980d81558,
            0xbfec7fba74b18102,
            0xbfdd19537e309692,
            0xbfefbb918e5cd3f0,
        ];
        assert_eq!(first.iter().map(|f| hex(*f)).collect::<Vec<_>>(), want);
        assert_eq!(hex(r.random()), 0x3f7591126e9a1a80);
        let mut r = Rng::new(11);
        assert_eq!(r.inc, 7937318808080196428804369945471644491);
        assert_eq!(hex(r.random()), 0x3fc074fd08112064);
        assert_eq!(hex(r.random()), 0x3fdff42b22b3035e);
        assert_eq!(r.state, 221254199352843659186242910468673896256);
    }

    #[test]
    fn the_tail_path_matches_too() {
        // 2M draws take the rare tail and wedge branches many times.
        let mut r = Rng::new(7);
        let x = r.normals(2_000_000);
        assert_eq!(hex(x[1_999_999]), 0xbfdbfb71d0cbe43b);
        assert_eq!(x.iter().filter(|v| v.abs() > R).count(), 483);
    }
}
