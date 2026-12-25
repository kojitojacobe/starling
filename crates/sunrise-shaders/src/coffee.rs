//! Starling: `.coffee` packs. A `.coffee` is a zip whose programs are `.material.moka` files
//! ([`crate::moka`]), opened as the `shaders` folder of a classic pack: what reads a [`crate::Pack`]
//! sees no difference.
//!
//! - `coffee.json`: the pack's identity, its options and its variants ([`Manifest`]). A variant is
//!   a profile of the pack (`profile.<name>`), which Auto picks on the GPUs it names.
//! - `materials/**.material.moka`: one program each. `META` ([`Material`]) says which, `SRCE`
//!   holds its GLSL and its includes.
//! - `data/` holds the pack's other files (`shaders.properties`, `lang/`...) and `textures/` its
//!   textures.
//!
//! A material may name another as its `fallback`: the program draws with that one when this
//! one needs a feature the game lacks (`requires`, the names of `iris.features.required`) or
//! doesn't translate. A pack with a file that doesn't read is refused whole.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io::{Read, Seek};
use std::sync::{Mutex, MutexGuard, PoisonError};

use serde::Deserialize;
use zip::ZipArchive;

use crate::pack::MAX_FILE;

/// All of a pack's files, unpacked.
const MAX_PACK: u64 = 512 << 20;
const MANIFEST: &str = "coffee.json";
/// What the game gives a `.coffee` pack's programs (uniforms, attributes, buffers), as a number a
/// change that breaks packs raises. A pack made for a later one is refused, with a message that
/// says so, instead of drawing wrong.
const INTERFACE: u32 = 1;

fn first_interface() -> u32 {
    1
}
const PROPERTIES: &str = "shaders.properties";
const STAGES: [&str; 4] = ["vsh", "fsh", "gsh", "csh"];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    format: u32,
    id: String,
    name: String,
    version: String,
    /// The [`INTERFACE`] the pack was made for.
    #[serde(default = "first_interface")]
    interface: u32,
    #[serde(default)]
    authors: Vec<String>,
    /// What the pack's GLSL declares, checked against it as the pack is made (`moka.py`).
    #[serde(default, rename = "options")]
    _options: BTreeMap<String, serde::de::IgnoredAny>,
    #[serde(default)]
    variants: Vec<Variant>,
    /// Kept for variants that follow the frame rate.
    #[serde(default, rename = "adaptive")]
    _adaptive: Option<serde::de::IgnoredAny>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Variant {
    name: String,
    /// The GPUs Auto picks it on: names, `*` for any text, in any case.
    #[serde(default)]
    gpu: Vec<String>,
    #[serde(default)]
    options: BTreeMap<String, serde_json::Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Material {
    format: u32,
    name: String,
    program: String,
    /// The dimension folder the program is of (`world-1`), empty for the pack's own.
    #[serde(default)]
    world: String,
    stages: Stages,
    #[serde(default)]
    render: Render,
    #[serde(default)]
    requires: Vec<String>,
    #[serde(default)]
    fallback: Option<String>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Stages {
    vertex: Option<String>,
    fragment: Option<String>,
    geometry: Option<String>,
    compute: Option<String>,
}

/// `blend.<program>` and `alphaTest.<program>`: `off`, or their words.
#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields, default)]
struct Render {
    blend: Option<serde_json::Value>,
    alpha_test: Option<serde_json::Value>,
}

/// An opened `.coffee`.
pub struct Coffee {
    about: String,
    fingerprint: String,
    variants: Vec<(String, Vec<String>)>,
    state: Mutex<State>,
}

struct State {
    /// By its path in the `shaders` folder.
    files: BTreeMap<String, Vec<u8>>,
    /// The materials of each program (`world-1/composite`): the one in use, then its fallbacks.
    programs: BTreeMap<String, VecDeque<Material>>,
    /// The programs that gave way to a fallback, each with its material's name.
    fallen: String,
}

impl Coffee {
    /// The pack in `zip`; the error says which file is wrong and how.
    pub fn open(zip: impl Read + Seek) -> Result<Self, String> {
        let mut zip = ZipArchive::new(zip).map_err(|e| format!("not a readable zip: {e}"))?;
        let manifest = manifest(&mut zip)?;
        let fingerprint = crate::pack::fingerprint(&mut zip);
        let mut files = BTreeMap::new();
        let mut materials = Vec::new();
        let mut held = 0;
        for i in 0..zip.len() {
            let entry = zip.by_index(i).map_err(|e| e.to_string())?;
            let path = entry.name().map_err(|e| e.to_string())?.into_owned();
            if entry.is_dir() {
                continue;
            }
            let own = path
                .strip_prefix("data/")
                .or_else(|| path.starts_with("textures/").then_some(&path[..]));
            let material = path.starts_with("materials/") && path.ends_with(".material.moka");
            if own.is_none() && !material {
                continue;
            }
            let bytes = unpack(entry, &path)?;
            if let Some(own) = own {
                add(&mut files, &mut held, own, bytes)?;
                continue;
            }
            let (about, sources) = material_file(&bytes).map_err(|e| format!("{path} {e}"))?;
            for (source, text) in sources {
                add(&mut files, &mut held, &source, text)?;
            }
            materials.push(about);
        }
        let programs = programs(materials)?;
        for material in programs.values().flatten() {
            for stage in material.stages.paths().into_iter().flatten() {
                if !files.contains_key(stage) {
                    return Err(format!("material `{}` lacks `{stage}`", material.name));
                }
            }
        }
        let mut properties = files.remove(PROPERTIES).unwrap_or_default();
        properties.extend(added_properties(&manifest, &programs)?.into_bytes());
        files.insert(PROPERTIES.to_owned(), properties);
        let spare = programs.values().map(|p| p.len() - 1).sum::<usize>();
        let about = format!(
            "`{}` {} ({}) by {}: {} programs, {spare} fallbacks, {} variants",
            manifest.name,
            manifest.version,
            manifest.id,
            if manifest.authors.is_empty() {
                "no one named".to_owned()
            } else {
                manifest.authors.join(", ")
            },
            programs.len(),
            manifest.variants.len(),
        );
        let mut state = State {
            files,
            programs,
            fallen: String::new(),
        };
        let bases: Vec<String> = state.programs.keys().cloned().collect();
        for base in &bases {
            state.place(base);
        }
        Ok(Self {
            about,
            fingerprint,
            variants: (manifest.variants.into_iter())
                .map(|v| (v.name, v.gpu))
                .collect(),
            state: Mutex::new(state),
        })
    }

    /// The name `coffee.json` gives the pack in `zip`, its other files unread.
    pub fn name(zip: impl Read + Seek) -> Option<String> {
        Some(manifest(&mut ZipArchive::new(zip).ok()?).ok()?.name)
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The pack in a line, for the log.
    pub fn about(&self) -> &str {
        &self.about
    }

    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }

    pub fn fallen(&self) -> String {
        self.state().fallen.clone()
    }

    /// The first variant that names the GPU `gpu`.
    pub fn variant_for(&self, gpu: &str) -> Option<&str> {
        let named = |patterns: &[String]| patterns.iter().any(|p| matches(p, gpu));
        let variant = self.variants.iter().find(|v| named(&v.1))?;
        Some(&variant.0)
    }

    pub fn read(&self, path: &str, cap: u64) -> Option<Vec<u8>> {
        let state = self.state();
        let file = state.files.get(path)?;
        (file.len() as u64 <= cap).then(|| file.clone())
    }

    pub fn exists(&self, path: &str) -> bool {
        self.state().files.contains_key(path)
    }

    pub fn paths(&self) -> Vec<String> {
        self.state().files.keys().cloned().collect()
    }

    /// Puts the next fallback of program `base` in its place, and gives its name; `None`
    /// when it has none left.
    pub fn fall_back(&self, base: &str) -> Option<String> {
        self.state().fall_back(base)
    }

    /// Leaves each program the first of its materials whose `requires` are all `supported`, or
    /// takes it out when none is: a note for each that changed.
    pub fn meet_requirements(&self, supported: impl Fn(&str) -> bool) -> Vec<String> {
        let mut state = self.state();
        let mut notes = Vec::new();
        let bases: Vec<String> = state.programs.keys().cloned().collect();
        for base in bases {
            while let Some(lacking) = state.programs[&base]
                .front()
                .and_then(|m| m.requires.iter().find(|r| !supported(r)).cloned())
            {
                match state.fall_back(&base) {
                    Some(next) => notes.push(format!(
                        "{base}: `{lacking}` is not supported, so it draws with its fallback `{next}`"
                    )),
                    None => {
                        state.take_out(&base);
                        state.programs.remove(&base);
                        notes.push(format!(
                            "{base}: left out: `{lacking}` is not supported and it has no fallback"
                        ));
                        break;
                    }
                }
            }
        }
        notes
    }
}

impl State {
    fn fall_back(&mut self, base: &str) -> Option<String> {
        let materials = self.programs.get_mut(base)?;
        if materials.len() < 2 {
            return None;
        }
        materials.pop_front();
        let name = materials.front()?.name.clone();
        self.take_out(base);
        self.place(base);
        self.fallen += &format!("{base} {name}\n");
        Some(name)
    }

    fn take_out(&mut self, base: &str) {
        for ext in STAGES {
            self.files.remove(&format!("{base}.{ext}"));
        }
    }

    /// Gives program `base` the stage files of its material in use: each includes the material's
    /// own, unless it is that file.
    fn place(&mut self, base: &str) {
        let Some(material) = self.programs.get(base).and_then(VecDeque::front) else {
            return;
        };
        for (path, ext) in material.stages.paths().into_iter().zip(STAGES) {
            let Some(path) = path else { continue };
            let stage = format!("{base}.{ext}");
            if stage != path {
                let include = format!("#include \"/{path}\"\n");
                self.files.insert(stage, include.into_bytes());
            }
        }
    }
}

impl Stages {
    /// In the order of [`STAGES`].
    fn paths(&self) -> [Option<&str>; 4] {
        [&self.vertex, &self.fragment, &self.geometry, &self.compute].map(Option::as_deref)
    }
}

fn manifest(zip: &mut ZipArchive<impl Read + Seek>) -> Result<Manifest, String> {
    let entry = zip
        .by_name(MANIFEST)
        .map_err(|_| format!("it has no {MANIFEST}"))?;
    let manifest: Manifest = serde_json::from_slice(&unpack(entry, MANIFEST)?)
        .map_err(|e| format!("{MANIFEST}: {e}"))?;
    if manifest.format != 1 {
        return Err(format!(
            "{MANIFEST}: format {} is not known here",
            manifest.format
        ));
    }
    if manifest.interface > INTERFACE {
        return Err(format!(
            "it was made for a newer Starling (interface {}, here {INTERFACE})",
            manifest.interface
        ));
    }
    Ok(manifest)
}

fn unpack(entry: impl Read, path: &str) -> Result<Vec<u8>, String> {
    let mut bytes = Vec::new();
    entry
        .take(MAX_FILE + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| format!("{path}: {e}"))?;
    if bytes.len() as u64 > MAX_FILE {
        return Err(format!("{path} is too large"));
    }
    Ok(bytes)
}

/// Adds the file `path`, which materials may share.
fn add(
    files: &mut BTreeMap<String, Vec<u8>>,
    held: &mut u64,
    path: &str,
    bytes: Vec<u8>,
) -> Result<(), String> {
    if crate::pack::normalize(path).as_deref() != Some(path) || path.is_empty() {
        return Err(format!("`{path}` is not a path in the pack"));
    }
    match files.get(path) {
        Some(there) if *there == bytes => return Ok(()),
        Some(_) => return Err(format!("two of its files differ in `{path}`")),
        None => {}
    }
    *held += bytes.len() as u64;
    if *held > MAX_PACK {
        return Err("it is too large".to_owned());
    }
    files.insert(path.to_owned(), bytes);
    Ok(())
}

type Sources = Vec<(String, Vec<u8>)>;

fn material_file(bytes: &[u8]) -> Result<(Material, Sources), String> {
    let chunks = crate::moka::read(bytes)?;
    let chunk = |tag: &crate::moka::Tag| chunks.get(tag).ok_or("lacks a chunk");
    let material: Material = serde_json::from_slice(chunk(b"META")?).map_err(|e| e.to_string())?;
    if material.format != 1 {
        return Err("is of a format not known here".to_owned());
    }
    let sources = sources(chunk(b"SRCE")?).ok_or("has a SRCE chunk that doesn't read")?;
    Ok((material, sources))
}

/// `SRCE`: a count (u32), then for each file its path's length (u16), its size (u32), its path
/// and its bytes.
fn sources(mut data: &[u8]) -> Option<Sources> {
    fn take<'a>(data: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
        let (taken, rest) = data.split_at_checked(n)?;
        *data = rest;
        Some(taken)
    }
    let count = u32::from_le_bytes(take(&mut data, 4)?.try_into().ok()?);
    let mut files = Vec::new();
    for _ in 0..count {
        let name = u16::from_le_bytes(take(&mut data, 2)?.try_into().ok()?);
        let size = u32::from_le_bytes(take(&mut data, 4)?.try_into().ok()?);
        let name = std::str::from_utf8(take(&mut data, name.into())?).ok()?;
        files.push((name.to_owned(), take(&mut data, size as usize)?.to_vec()));
    }
    data.is_empty().then_some(files)
}

/// Each program's materials: the one no other falls back to, then its fallbacks in turn.
fn programs(materials: Vec<Material>) -> Result<BTreeMap<String, VecDeque<Material>>, String> {
    let mut named = BTreeMap::new();
    for material in materials {
        let name = material.name.clone();
        if named.insert(name.clone(), material).is_some() {
            return Err(format!("two materials are named `{name}`"));
        }
    }
    let spare: BTreeSet<String> = named.values().filter_map(|m| m.fallback.clone()).collect();
    let first: Vec<String> = (named.keys())
        .filter(|n| !spare.contains(*n))
        .cloned()
        .collect();
    let mut programs = BTreeMap::new();
    for name in first {
        let base = |m: &Material| match m.world.as_str() {
            "" => m.program.clone(),
            world => format!("{world}/{}", m.program),
        };
        let mut chain = VecDeque::new();
        let mut next = Some(name.clone());
        while let Some(at) = next {
            let material = named.remove(&at).ok_or_else(|| {
                format!("`{at}`, a fallback of `{name}`, is missing or used twice")
            })?;
            next = material.fallback.clone();
            chain.push_back(material);
        }
        let of = base(&chain[0]);
        if let Some(other) = chain.iter().find(|m| base(m) != of) {
            return Err(format!(
                "`{}`, a fallback of `{name}`, is of another program",
                other.name
            ));
        }
        if programs.insert(of.clone(), chain).is_some() {
            return Err(format!("two materials are of program `{of}`"));
        }
    }
    // Materials that only fall back to each other are nobody's first.
    match named.keys().next() {
        Some(round) => Err(format!("the fallbacks of `{round}` lead back to it")),
        None if programs.is_empty() => Err("it has no materials".to_owned()),
        None => Ok(programs),
    }
}

/// What `coffee.json` and the materials add to `shaders.properties`.
fn added_properties(
    manifest: &Manifest,
    programs: &BTreeMap<String, VecDeque<Material>>,
) -> Result<String, String> {
    let mut lines = String::from("\n");
    let words = |value: &serde_json::Value| match value {
        serde_json::Value::Array(words) => (words.iter().map(word))
            .collect::<Option<Vec<_>>>()
            .map(|w| w.join(" ")),
        one => word(one),
    };
    for material in programs.values().filter_map(VecDeque::front) {
        let Render { blend, alpha_test } = &material.render;
        for (key, value) in [("blend", blend), ("alphaTest", alpha_test)] {
            let Some(value) = value else { continue };
            let value = words(value)
                .ok_or_else(|| format!("material `{}`: `{key}` is not one", material.name))?;
            lines += &format!("{key}.{}={value}\n", material.program);
        }
    }
    for variant in &manifest.variants {
        let bad = || format!("{MANIFEST}: variant `{}` doesn't read", variant.name);
        if word(&variant.name.as_str().into()).is_none() {
            return Err(bad());
        }
        lines += &format!("profile.{}=", variant.name);
        for (option, value) in &variant.options {
            word(&option.as_str().into()).ok_or_else(bad)?;
            lines += &match value {
                serde_json::Value::Bool(true) => format!("{option} "),
                serde_json::Value::Bool(false) => format!("!{option} "),
                other => format!("{option}={} ", word(other).ok_or_else(bad)?),
            };
        }
        lines.push('\n');
    }
    Ok(lines)
}

/// A number or a string that stays one word of a `.properties` line.
fn word(value: &serde_json::Value) -> Option<String> {
    let text = match value {
        serde_json::Value::Number(n) => n.to_string(),
        serde_json::Value::String(s) => s.clone(),
        _ => return None,
    };
    let plain = |c: char| c.is_ascii_alphanumeric() || "_.+-".contains(c);
    (!text.is_empty() && text.chars().all(plain)).then_some(text)
}

/// Whether `text` is what `pattern` says, `*` for any text, in any case.
fn matches(pattern: &str, text: &str) -> bool {
    let (pattern, text) = (pattern.to_lowercase(), text.to_lowercase());
    let mut parts = pattern.split('*');
    let Some(mut rest) = text.strip_prefix(parts.next().unwrap_or_default()) else {
        return false;
    };
    let Some(last) = parts.next_back() else {
        return rest.is_empty();
    };
    for part in parts {
        let Some(at) = rest.find(part) else {
            return false;
        };
        rest = &rest[at + part.len()..];
    }
    rest.ends_with(last)
}

#[cfg(test)]
#[path = "coffee/tests.rs"]
mod tests;
