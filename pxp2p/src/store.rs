//! On-disk CAS shared byte-for-byte with the Python BlockStore.
//! Layout: <root>/blocks/<h0h1>/<h2h3>/<hex>   CID = "blake2b:<64 hex>"
use anyhow::{anyhow, Result};
use blake2::digest::{Update, VariableOutput};
use blake2::Blake2bVar;
use std::{
    collections::HashMap,
    fs::{File, OpenOptions},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

#[cfg(unix)]
use std::os::unix::fs::FileExt;

pub fn cid_of(payload: &[u8]) -> String {
    let mut h = Blake2bVar::new(32).expect("32 is a valid blake2b length");
    h.update(payload);
    let mut out = [0u8; 32];
    h.finalize_variable(&mut out).expect("32-byte output");
    format!("blake2b:{}", hex::encode(out))
}

#[derive(Clone)]
pub struct Store {
    root: PathBuf,
    parts: Arc<Mutex<HashMap<String, Partial>>>,
}

struct Partial {
    total: u64,
    spans: Vec<(u64, u64)>, // exclusive-end, sorted, disjoint
}

impl Store {
    pub fn new(root: impl AsRef<Path>) -> Result<Self> {
        let root = root.as_ref().to_path_buf();
        std::fs::create_dir_all(root.join("blocks"))?;
        Ok(Self {
            root,
            parts: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    fn path(&self, cid: &str) -> Result<PathBuf> {
        let hexd = cid
            .split_once(':')
            .map(|(_, h)| h)
            .ok_or_else(|| anyhow!("malformed cid {cid}"))?;
        if hexd.len() < 4 || !hexd.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(anyhow!("malformed cid {cid}"));
        }
        Ok(self
            .root
            .join("blocks")
            .join(&hexd[0..2])
            .join(&hexd[2..4])
            .join(hexd))
    }

    pub fn has(&self, cid: &str) -> bool {
        self.path(cid).map(|p| p.exists()).unwrap_or(false)
    }

    pub fn get(&self, cid: &str) -> Result<Vec<u8>> {
        let p = self.path(cid)?;
        let data = std::fs::read(&p)?;
        // Verify on read: never serve bytes we cannot vouch for.
        if cid_of(&data) != cid {
            let _ = std::fs::rename(&p, p.with_extension("corrupt"));
            return Err(anyhow!("corrupt block {cid} quarantined"));
        }
        Ok(data)
    }

    pub fn len(&self, cid: &str) -> Result<u64> {
        Ok(std::fs::metadata(self.path(cid)?)?.len())
    }

    /// Read one inclusive byte range without reading and hashing the full block.
    ///
    /// `put` names immutable files from their content hash, and the receiver
    /// verifies the fully reassembled payload before installing it. Re-hashing
    /// the complete file for every parallel range multiplies disk and CPU work
    /// by the range count and, because requests are served on the swarm loop,
    /// stalls every other libp2p protocol behind that work.
    pub fn get_range(&self, cid: &str, lo: u64, hi: u64) -> Result<Vec<u8>> {
        let path = self.path(cid)?;
        let mut file = File::open(path)?;
        let total = file.metadata()?.len();
        if lo > hi || hi >= total {
            return Err(anyhow!("bad range {lo}:{hi} for {cid} ({total} bytes)"));
        }
        let count = hi - lo + 1;
        let count = usize::try_from(count).map_err(|_| anyhow!("range too large"))?;
        let mut data = vec![0u8; count];
        file.seek(SeekFrom::Start(lo))?;
        file.read_exact(&mut data)?;
        Ok(data)
    }

    pub fn put(&self, payload: &[u8]) -> Result<String> {
        let cid = cid_of(payload);
        let p = self.path(&cid)?;
        if p.exists() {
            return Ok(cid);
        }
        std::fs::create_dir_all(p.parent().unwrap())?;
        let tmp = p.with_extension(format!("tmp{}", std::process::id()));
        std::fs::write(&tmp, payload)?;
        std::fs::rename(&tmp, &p)?; // atomic; concurrent writers converge
        Ok(cid)
    }

    fn part_path(&self, cid: &str) -> Result<PathBuf> {
        Ok(self.path(cid)?.with_extension("part"))
    }

    /// Write an inclusive byte range of a striped push. Returns true when
    /// the full CID is installed and verified.
    pub fn put_range(
        &self,
        cid: &str,
        total: u64,
        lo: u64,
        hi: u64,
        data: &[u8],
    ) -> Result<bool> {
        if hi < lo {
            return Err(anyhow!("bad range {lo}:{hi}"));
        }
        let expect = (hi - lo + 1) as usize;
        if data.len() != expect {
            return Err(anyhow!(
                "range {lo}:{hi} is {expect} bytes, payload {}",
                data.len()
            ));
        }
        if hi >= total {
            return Err(anyhow!("range {lo}:{hi} exceeds total {total}"));
        }
        if self.has(cid) {
            return Ok(true);
        }
        let part = self.part_path(cid)?;
        std::fs::create_dir_all(part.parent().unwrap())?;
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .read(true)
            .open(&part)?;
        file.set_len(total)?;
        #[cfg(unix)]
        file.write_all_at(data, lo)?;
        #[cfg(not(unix))]
        {
            let mut file = file;
            file.seek(SeekFrom::Start(lo))?;
            file.write_all(data)?;
        }
        let complete = {
            let mut map = self.parts.lock().expect("partial map");
            let entry = map.entry(cid.to_string()).or_insert(Partial {
                total,
                spans: Vec::new(),
            });
            if entry.total != total {
                return Err(anyhow!(
                    "partial total changed for {cid}: {} vs {total}",
                    entry.total
                ));
            }
            insert_span(&mut entry.spans, lo, hi + 1);
            covered(&entry.spans, total)
        };
        if !complete {
            return Ok(false);
        }
        let hashed = {
            let mut buf = vec![0u8; total as usize];
            let file = File::open(&part)?;
            #[cfg(unix)]
            file.read_exact_at(&mut buf, 0)?;
            #[cfg(not(unix))]
            {
                let mut file = file;
                file.read_exact(&mut buf)?;
            }
            cid_of(&buf)
        };
        if hashed != cid {
            let _ = std::fs::remove_file(&part);
            self.parts.lock().expect("partial map").remove(cid);
            return Err(anyhow!("striped push hashed {hashed}, claimed {cid}"));
        }
        std::fs::rename(&part, self.path(cid)?)?;
        self.parts.lock().expect("partial map").remove(cid);
        Ok(true)
    }

    pub fn list(&self) -> Vec<String> {
        let mut out = Vec::new();
        let base = self.root.join("blocks");
        for a in std::fs::read_dir(&base).into_iter().flatten().flatten() {
            for b in std::fs::read_dir(a.path()).into_iter().flatten().flatten() {
                for f in std::fs::read_dir(b.path()).into_iter().flatten().flatten() {
                    if let Some(n) = f.file_name().to_str() {
                        if n.len() == 64 && n.chars().all(|c| c.is_ascii_hexdigit()) {
                            out.push(format!("blake2b:{n}"));
                        }
                    }
                }
            }
        }
        out
    }
}

fn insert_span(spans: &mut Vec<(u64, u64)>, lo: u64, hi: u64) {
    spans.push((lo, hi));
    spans.sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::new();
    for (a, b) in spans.drain(..) {
        if let Some((_, end)) = out.last_mut() {
            if a <= *end {
                *end = (*end).max(b);
                continue;
            }
        }
        out.push((a, b));
    }
    *spans = out;
}

fn covered(spans: &[(u64, u64)], total: u64) -> bool {
    matches!(spans, [(0, end)] if *end == total)
}

#[cfg(test)]
mod tests {
    use super::Store;

    struct TestDir(std::path::PathBuf);

    impl TestDir {
        fn new(label: &str) -> Self {
            let root = std::env::temp_dir().join(format!(
                "pxp2p-store-{}-{}-{}",
                label,
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap()
                    .as_nanos()
            ));
            std::fs::create_dir(&root).unwrap();
            Self(root)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn test_directory_is_removed_during_unwind() {
        let root = TestDir::new("unwind");
        let path = root.0.clone();
        std::fs::write(path.join("partial.bin"), b"interrupted fixture").unwrap();
        assert!(std::panic::catch_unwind(move || {
            let _root = root;
            panic!("injected fixture failure");
        })
        .is_err());
        assert!(!path.exists());
    }

    #[test]
    fn ranged_reads_are_inclusive_and_bounded() {
        let root = TestDir::new("range");
        let store = Store::new(&root.0).unwrap();
        let payload = b"0123456789abcdef";
        let cid = store.put(payload).unwrap();

        assert_eq!(store.len(&cid).unwrap(), payload.len() as u64);
        assert_eq!(store.get_range(&cid, 3, 8).unwrap(), b"345678");
        assert!(store.get_range(&cid, 8, 7).is_err());
        assert!(store.get_range(&cid, 0, payload.len() as u64).is_err());

    }

    #[test]
    fn striped_push_installs_only_after_every_byte_arrives() {
        let root = TestDir::new("stripe");
        let store = Store::new(&root.0).unwrap();
        let payload = b"abcdefghijklmnopqrstuvwxyz012345";
        let cid = super::cid_of(payload);
        let total = payload.len() as u64;
        assert!(!store
            .put_range(&cid, total, 0, 15, &payload[..16])
            .unwrap());
        assert!(!store.has(&cid));
        assert!(store
            .put_range(&cid, total, 16, total - 1, &payload[16..])
            .unwrap());
        assert_eq!(store.get(&cid).unwrap(), payload);
    }

    #[test]
    fn span_merge_covers_the_whole_file() {
        let mut spans = Vec::new();
        super::insert_span(&mut spans, 8, 16);
        super::insert_span(&mut spans, 0, 8);
        super::insert_span(&mut spans, 16, 32);
        assert!(super::covered(&spans, 32));
    }
}
