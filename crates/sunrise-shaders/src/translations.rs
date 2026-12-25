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
//! An entry is a `.moka` container ([`crate::moka`]) with one chunk, `IRNG`. An entry that doesn't
//! read back whole is translated again and replaced. New entries are written once the load is
//! over, on a thread of their own ([`finish`]).

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock, PoisonError};

use serde::{Serialize, de::DeserializeOwned};
use sha2::{Digest, Sha256};

use crate::{Error, Macros, Pack, Preprocessed};

const TAG: &crate::moka::Tag = b"IRNG";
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

/// After a load: writes what it translated and brings the folder back to its size, on a thread of
/// its own.
pub(crate) fn finish() {
    let Some(store) = STORE.get() else { return };
    let new = store.take_new();
    if new.is_empty() {
        return;
    }
    // Without a thread nothing is kept, and the next load translates again.
    let _ = std::thread::Builder::new()
        .name("Shader cache".into())
        .spawn(move || {
            let started = std::time::Instant::now();
            let count = new.len();
            let written = store.write(new);
            let (entries, held) = store.trim(MAX_FOLDER);
            let mib = |bytes: u64| bytes as f64 / f64::from(1 << 20);
            log::info!(
                "shader cache: {} of {count} new entries written ({:.2} MiB) in {} ms; \
                 it holds {entries} ({:.1} MiB)",
                written.0,
                mib(written.1),
                started.elapsed().as_millis(),
                mib(held),
            );
        });
}

/// The stage files one load reads, as the preprocessor left them. Those of an archive are kept in
/// an entry of their own, so that the next load of the pack in this dimension with the same
/// options reads that one entry instead of unpacking and preprocessing them all.
pub(crate) struct Sources {
    /// The entry they are kept in, if any.
    entry: Option<(&'static Store, String)>,
    /// By the fallbacks in use (`Pack::fallen`) and the stage's path.
    read: RefCell<BTreeMap<(String, String), Preprocessed>>,
    new: Cell<bool>,
}

impl Sources {
    pub fn open(pack: &Pack, folder: &str, macros: &Macros) -> Self {
        Self::open_in(STORE.get(), pack, folder, macros)
    }

    fn open_in(store: Option<&'static Store>, pack: &Pack, folder: &str, macros: &Macros) -> Self {
        let entry = store.and_then(|store| {
            let (files, options) = (pack.fingerprint()?, pack.option_values());
            Some((
                store,
                store.name("sources", &[], &(files, folder, options, macros)),
            ))
        });
        let kept = (entry.as_ref()).and_then(|(store, name)| read(&store.folder.join(name)));
        Self {
            entry,
            read: RefCell::new(kept.unwrap_or_default()),
            new: Cell::new(false),
        }
    }

    /// The stage file `path` of `pack`: read back, or as `preprocess` makes it.
    pub fn stage(
        &self,
        pack: &Pack,
        path: &str,
        preprocess: impl FnOnce() -> Preprocessed,
    ) -> Preprocessed {
        let key = (pack.fallen(), path.to_owned());
        if let Some(stage) = self.read.borrow().get(&key) {
            crate::post::count_read_back();
            return stage.clone();
        }
        let stage = preprocess();
        self.read.borrow_mut().insert(key, stage.clone());
        self.new.set(true);
        stage
    }

    /// Keeps the stages with the load's programs ([`finish`]), when some were not kept yet.
    pub fn keep(self) {
        if let Some((store, name)) = self.entry
            && self.new.get()
            && let Ok(entry) = postcard::to_stdvec(&self.read.into_inner())
            && entry.len() as u64 <= MAX_ENTRY
        {
            store.new_entries().insert(name, entry);
        }
    }
}

struct Store {
    folder: PathBuf,
    build: String,
    /// The entries of this load, by name, not written yet.
    new: Mutex<BTreeMap<String, Vec<u8>>>,
}

impl Store {
    fn new(folder: PathBuf, build: &str) -> Self {
        Self {
            folder,
            build: build.to_owned(),
            new: Mutex::default(),
        }
    }

    fn new_entries(&self) -> std::sync::MutexGuard<'_, BTreeMap<String, Vec<u8>>> {
        self.new.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn take_new(&self) -> BTreeMap<String, Vec<u8>> {
        std::mem::take(&mut *self.new_entries())
    }

    fn kept<T: Serialize + DeserializeOwned>(
        &self,
        kind: &str,
        stages: &[&Preprocessed],
        inputs: &dyn std::fmt::Debug,
        translate: impl FnOnce() -> Result<T, Vec<Error>>,
    ) -> Result<T, Vec<Error>> {
        let name = self.name(kind, stages, inputs);
        // Programs of one pack are often the same one.
        let again = (self.new_entries().get(&name)).and_then(|e| postcard::from_bytes(e).ok());
        if let Some(program) = again.or_else(|| read(&self.folder.join(&name))) {
            crate::post::count_kept();
            return Ok(program);
        }
        let program = translate()?;
        if let Ok(entry) = postcard::to_stdvec(&program)
            && entry.len() as u64 <= MAX_ENTRY
        {
            self.new_entries().insert(name, entry);
        }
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
        format!("{kind}-{hash}.mokacache")
    }

    /// Writes `entries`: how many were, and their bytes. One that wasn't (no room, a folder that
    /// can't be made) is translated again the next time.
    fn write(&self, entries: BTreeMap<String, Vec<u8>>) -> (usize, u64) {
        let mut written = (0, 0);
        let _ = std::fs::create_dir_all(&self.folder);
        for (name, program) in entries {
            let file = crate::moka::write(TAG, &program);
            let path = self.folder.join(name);
            // Beside itself and renamed over, so a run killed while it writes leaves no half
            // entry.
            let new = path.with_extension("tmp");
            if std::fs::write(&new, &file).is_ok() && std::fs::rename(&new, path).is_ok() {
                written.0 += 1;
                written.1 += file.len() as u64;
            }
        }
        written
    }

    /// Drops the entries used longest ago past `limit` bytes: how many are left, and their bytes.
    fn trim(&self, limit: u64) -> (usize, u64) {
        let Ok(folder) = std::fs::read_dir(&self.folder) else {
            return (0, 0);
        };
        let mut entries: Vec<_> = folder
            .flatten()
            .filter_map(|e| {
                let about = e.metadata().ok().filter(std::fs::Metadata::is_file)?;
                Some((about.modified().ok()?, about.len(), e.path()))
            })
            .collect();
        let mut held: u64 = entries.iter().map(|e| e.1).sum();
        let mut left = entries.len();
        entries.sort();
        for (_, size, path) in entries {
            if held <= limit {
                break;
            }
            if std::fs::remove_file(path).is_ok() {
                held -= size;
                left -= 1;
            }
        }
        (left, held)
    }
}

/// The program of the entry at `path`, or `None` when there is none that reads back whole.
fn read<T: DeserializeOwned>(path: &Path) -> Option<T> {
    // Its container takes a little more than the program.
    if std::fs::metadata(path).ok()?.len() > MAX_ENTRY + 1024 {
        return None;
    }
    let chunks = crate::moka::read(&std::fs::read(path).ok()?).ok()?;
    let program = postcard::from_bytes(chunks.get(TAG)?).ok()?;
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
        store.write(store.take_new());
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

    /// A load reads a pack's stages back while the pack, its options and its macros are the same.
    #[test]
    fn a_packs_stages_read_back_until_something_they_come_from_changes() {
        let dir = tempfile::tempdir().unwrap();
        let store: &'static Store = Box::leak(Box::new(Store::new(dir.path().into(), "build")));
        let pack = |red: &str| {
            let source = format!("#define RED {red} // [0.5 1.0]\nfloat red = RED;\n");
            let files = [("shaders/final.fsh", source)];
            Pack::from_zip_bytes("p.zip", crate::pack::tests::zip(&files)).unwrap()
        };
        let macros = Macros::standard();
        let read = |pack: &Pack, folder: &str, macros: &Macros| {
            let sources = Sources::open_in(Some(store), pack, folder, macros);
            let mut made = false;
            let stage = sources.stage(pack, "final.fsh", || {
                made = true;
                crate::preprocess(pack, "final.fsh", macros)
            });
            sources.keep();
            store.write(store.take_new());
            (format!("{stage:?}"), made)
        };
        let (first, made) = read(&pack("0.5"), "", &macros);
        assert!(made);
        assert_eq!(read(&pack("0.5"), "", &macros), (first.clone(), false));

        let (other, made) = read(&pack("1.0"), "", &macros);
        assert!(made && other != first);
        let chosen = BTreeMap::from([("RED".to_owned(), "1.0".to_owned())]);
        let (option, made) = read(&pack("0.5").with_chosen(chosen), "", &macros);
        assert!(made && option != first);
        let mut more = macros.clone();
        more.define("MORE", "1");
        assert!(read(&pack("0.5"), "", &more).1);
        assert!(read(&pack("0.5"), "world-1", &macros).1);
        assert!(!read(&pack("0.5"), "", &macros).1);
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
