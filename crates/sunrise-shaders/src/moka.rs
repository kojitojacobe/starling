//! Starling: a pack's translated programs kept on disk between runs, so that a load reads them back
//! instead of translating its GLSL again. The driver's own compiled pipelines are kept apart
//! (`wgpu::hal::vulkan::disk_cache`).
//!
//! The application names a folder with [`keep_translations`]; without it every program is
//! translated. An entry's name is a hash of all a translation depends on: the preprocessed stages
//! (the pack's options are in them), what the game adds to them, the device's limits and the
//! build of the translator. So an entry is right or unused, never out of date, and changing an
//! option translates only the programs it reaches.
//!
//! An entry is a `.moka` container with one chunk, `IRNG`. Little-endian: `MOKA`, the major and
//! minor version (u16 each), the number of chunks (u32), the SHA-256 of the rest; then for each
//! chunk its tag, its codec (u32, 0: stored as it is), its offset, stored size and size (u64
//! each); then the data. An entry that doesn't read back whole is translated again and replaced.

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use serde::{Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};

use crate::{Error, Preprocessed};

const MAGIC: &[u8; 4] = b"MOKA";
const VERSION: [u16; 2] = [0, 1];
const TAG: &[u8; 4] = b"IRNG";
/// The header and the one chunk's table entry, which the data follows.
const HEADER: usize = 44;
const START: usize = HEADER + 32;
/// A larger entry is neither kept nor read.
const MAX_ENTRY: u64 = 32 << 20;
/// What the folder may hold: past it the entries used longest ago go.
const MAX_FOLDER: u64 = 64 << 20;

static STORE: OnceLock<Store> = OnceLock::new();

/// Keeps translated programs in `folder` from now on. `build` names the build of the game: a
/// translation is read back only by the build that made it. The first call counts.
pub fn keep_translations(folder: PathBuf, build: &str) {
    let _ = STORE.set(Store::new(folder, build));
}

/// The program `translate` makes of `stages`, read back when it was kept. `kind` names the
/// translation and `inputs` all it takes besides the stages. A refusal is not kept.
pub(crate) fn kept<T: Serialize + DeserializeOwned>(
    kind: &str,
    stages: &[&Preprocessed],
    inputs: &dyn std::fmt::Debug,
    translate: impl FnOnce() -> Result<T, Vec<Error>>,
) -> Result<T, Vec<Error>> {
    match STORE.get() {
        Some(store) => store.kept(kind, stages, inputs, translate),
        None => translate(),
    }
}

/// Brings the folder back to its size, after a load.
pub(crate) fn trim() {
    if let Some(store) = STORE.get() {
        store.trim(MAX_FOLDER);
    }
}

struct Store {
    folder: PathBuf,
    build: String,
}

impl Store {
    fn new(folder: PathBuf, build: &str) -> Self {
        Self {
            folder,
            build: build.to_owned(),
        }
    }

    fn kept<T: Serialize + DeserializeOwned>(
        &self,
        kind: &str,
        stages: &[&Preprocessed],
        inputs: &dyn std::fmt::Debug,
        translate: impl FnOnce() -> Result<T, Vec<Error>>,
    ) -> Result<T, Vec<Error>> {
        let path = self.folder.join(self.name(kind, stages, inputs));
        if let Some(program) = read(&path) {
            crate::post::count_kept();
            return Ok(program);
        }
        let program = translate()?;
        // Not written (no room, a folder that can't be made): translated again the next time.
        let _ = self.write(&path, &program);
        Ok(program)
    }

    fn name(&self, kind: &str, stages: &[&Preprocessed], inputs: &dyn std::fmt::Debug) -> String {
        let mut key = Key(Sha256::new());
        key.text(&self.build);
        key.text(kind);
        key.text(&format!("{inputs:?}"));
        for stage in stages {
            stage.key(&mut key);
        }
        let hash: String = key
            .0
            .finalize()
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        format!("{kind}-{hash}.moka")
    }

    fn write(&self, path: &Path, program: &impl Serialize) -> std::io::Result<()> {
        let data = postcard::to_stdvec(program).map_err(std::io::Error::other)?;
        let size = data.len() as u64;
        if size > MAX_ENTRY {
            return Ok(());
        }
        let mut rest = Vec::with_capacity(START - HEADER + data.len());
        rest.extend_from_slice(TAG);
        rest.extend_from_slice(&0u32.to_le_bytes());
        for field in [START as u64, size, size] {
            rest.extend_from_slice(&field.to_le_bytes());
        }
        rest.extend_from_slice(&data);
        let mut file = Vec::with_capacity(HEADER + rest.len());
        file.extend_from_slice(MAGIC);
        file.extend(VERSION.iter().flat_map(|v| v.to_le_bytes()));
        file.extend_from_slice(&1u32.to_le_bytes());
        file.extend_from_slice(&Sha256::digest(&rest));
        file.extend_from_slice(&rest);
        std::fs::create_dir_all(&self.folder)?;
        // Beside itself and renamed over, so a run killed while it writes leaves no half entry.
        let new = path.with_extension("tmp");
        std::fs::write(&new, file)?;
        std::fs::rename(&new, path)
    }

    fn trim(&self, limit: u64) {
        let Ok(folder) = std::fs::read_dir(&self.folder) else {
            return;
        };
        let mut entries: Vec<_> = folder
            .flatten()
            .filter_map(|e| {
                let about = e.metadata().ok().filter(std::fs::Metadata::is_file)?;
                Some((about.modified().ok()?, about.len(), e.path()))
            })
            .collect();
        let mut held: u64 = entries.iter().map(|e| e.1).sum();
        entries.sort();
        for (_, size, path) in entries {
            if held <= limit {
                return;
            }
            if std::fs::remove_file(path).is_ok() {
                held -= size;
            }
        }
    }
}

/// The program of the entry at `path`, or `None` when there is none that reads back whole.
fn read<T: DeserializeOwned>(path: &Path) -> Option<T> {
    if std::fs::metadata(path).ok()?.len() > MAX_ENTRY + START as u64 {
        return None;
    }
    let file = std::fs::read(path).ok()?;
    let (header, rest) = file.split_at_checked(HEADER)?;
    let (table, data) = rest.split_at_checked(START - HEADER)?;
    let whole = header.starts_with(MAGIC)
        && header[4..6] == VERSION[0].to_le_bytes()
        && header[12..] == *Sha256::digest(rest)
        && table.starts_with(TAG);
    let program = postcard::from_bytes(whole.then_some(data)?).ok()?;
    // Used now: `trim` drops the entries used longest ago first.
    if let Ok(entry) = std::fs::File::options().append(true).open(path) {
        let _ = entry.set_modified(std::time::SystemTime::now());
    }
    Some(program)
}

/// The hash an entry is named by. Each part goes in with its length, so no two lists of parts
/// make the same bytes.
pub(crate) struct Key(Sha256);

impl Key {
    pub fn text(&mut self, text: &str) {
        self.number(text.len());
        self.0.update(text);
    }

    pub fn number(&mut self, n: usize) {
        self.0.update((n as u64).to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Program, Target, translate_composite};

    const VERTEX: &str =
        "out vec2 uv;\nvoid main() { gl_Position = ftransform(); uv = gl_MultiTexCoord0.xy; }";

    fn stage(file: &str, code: &str) -> Preprocessed {
        let mut stage = Preprocessed::from_source(file, code);
        stage.version = Some((330, Some("compatibility".to_owned())));
        stage
    }

    fn fragment(red: &str) -> Preprocessed {
        stage(
            "composite.fsh",
            &format!(
                "uniform float wetness;\nuniform sampler2D colortex0;\nin vec2 uv;\nvoid main() {{ gl_FragData[0] = texture(colortex0, uv) * vec4({red}, wetness, 0.0, 1.0); }}"
            ),
        )
    }

    /// The program through `store`, and whether it was translated.
    fn load(store: &Store, fragment: &Preprocessed) -> (Program, bool) {
        let vertex = stage("composite.vsh", VERTEX);
        let limits = naga::front::glsl::InterfaceLimits::WGPU_DEFAULT;
        let mut translated = false;
        let program = store
            .kept(
                "composite",
                &[&vertex, fragment],
                &(Target::Buffers, limits),
                || {
                    translated = true;
                    translate_composite(&vertex, fragment, Target::Buffers, limits)
                },
            )
            .unwrap();
        (program, translated)
    }

    fn spirv(module: &naga::Module) -> Vec<u32> {
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(module)
        .unwrap();
        naga::back::spv::write_vec(module, &info, &naga::back::spv::Options::default(), None)
            .unwrap()
    }

    #[test]
    fn a_kept_program_reads_back_as_it_was_translated() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(dir.path().join("moka"), "build 1");
        let (made, translated) = load(&store, &fragment("0.5"));
        assert!(translated);
        let (read, translated) = load(&store, &fragment("0.5"));
        assert!(!translated);
        assert_eq!(spirv(&read.vertex), spirv(&made.vertex));
        assert_eq!(spirv(&read.fragment), spirv(&made.fragment));
        assert_eq!(read.interface, made.interface);
        assert_eq!(read.varyings, made.varyings);
        assert_eq!(read.notes, made.notes);
        // Another source and another build are other programs.
        assert!(load(&store, &fragment("0.25")).1);
        assert!(
            load(
                &Store::new(dir.path().join("moka"), "build 2"),
                &fragment("0.5")
            )
            .1
        );
    }

    #[test]
    fn a_damaged_entry_is_translated_again() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(dir.path().to_owned(), "build");
        load(&store, &fragment("0.5"));
        let entry = std::fs::read_dir(dir.path())
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let whole = std::fs::read(&entry).unwrap();
        let mut flipped = whole.clone();
        *flipped.last_mut().unwrap() ^= 1;
        for damaged in [&whole[..whole.len() / 2], &whole[..10], &[], &flipped[..]] {
            std::fs::write(&entry, damaged).unwrap();
            assert!(load(&store, &fragment("0.5")).1);
            assert!(!load(&store, &fragment("0.5")).1);
        }
    }

    #[test]
    fn a_full_folder_drops_what_was_used_longest_ago() {
        let dir = tempfile::tempdir().unwrap();
        let store = Store::new(dir.path().to_owned(), "build");
        let now = std::time::SystemTime::now();
        for (name, age) in [("old", 300), ("older", 400), ("new", 1)] {
            let path = dir.path().join(name);
            std::fs::write(&path, [0; 100]).unwrap();
            let file = std::fs::File::options().append(true).open(path).unwrap();
            file.set_modified(now - std::time::Duration::from_secs(age))
                .unwrap();
        }
        store.trim(250);
        assert!(!dir.path().join("older").exists());
        assert!(dir.path().join("old").exists() && dir.path().join("new").exists());
    }
}
