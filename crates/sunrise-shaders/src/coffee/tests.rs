//! `.coffee` packs through [`Pack`], as the game opens them.

use std::io::Write;

use crate::pack::tests::zip;
use crate::{GameInputs, Macros, Pack, PackError, Post, load_post, read_properties};

const VERTEX: &str = "#version 120\nvarying vec2 uv;\nvoid main() { gl_Position = ftransform(); uv = gl_MultiTexCoord0.xy; }\n";
const FRAGMENT: &str = "#version 120\n#include \"/lib/look.glsl\"\nuniform sampler2D colortex0;\nvarying vec2 uv;\nvoid main() { gl_FragData[0] = texture2D(colortex0, uv) * look(); }\n";
const BROKEN: &str = "#version 120\nvoid main() { gl_FragData[0] = nothing_of_the_kind(1.0); }\n";
const LOOK: &str = "#define WARM\n#define STEPS 4 // [2 4 8]\nvec4 look() {\n#ifdef WARM\n    return vec4(STEPS);\n#else\n    return vec4(0.0);\n#endif\n}\n";
const MANIFEST: &str = r#"{
    "format": 1, "id": "test", "name": "Test Pack", "version": "1.2.0",
    "options": { "WARM": { "default": true } },
    "variants": [
        { "name": "light", "gpu": ["Adreno (TM) 6*", "*G57*"],
          "options": { "WARM": false, "STEPS": 2 } },
        { "name": "by_hand", "options": { "STEPS": 8 } }
    ],
    "adaptive": { "target_fps": 60 }
}"#;

fn material(meta: &str, sources: &[(&str, &str)]) -> Vec<u8> {
    let mut srce = (sources.len() as u32).to_le_bytes().to_vec();
    for (path, text) in sources {
        srce.extend((path.len() as u16).to_le_bytes());
        srce.extend((text.len() as u32).to_le_bytes());
        srce.extend(path.bytes().chain(text.bytes()));
    }
    crate::moka::write_all(&[(b"META", meta.as_bytes()), (b"SRCE", &srce)])
}

/// `composite`'s material `name` with the fragment stage `fragment`, and `more` of its fields.
fn composite(name: &str, fragment: &str, more: &str) -> Vec<u8> {
    let stage = format!("programs/{name}.fsh");
    material(
        &format!(
            r#"{{ "format": 1, "name": "{name}", "program": "composite",
                "stages": {{ "vertex": "programs/quad.vsh", "fragment": "{stage}" }}{more} }}"#
        ),
        &[
            ("programs/quad.vsh", VERTEX),
            (&stage, fragment),
            ("lib/look.glsl", LOOK),
        ],
    )
}

fn open(files: &[(&str, &[u8])]) -> Result<Pack, PackError> {
    let mut file = tempfile::Builder::new()
        .suffix(".coffee")
        .tempfile()
        .unwrap();
    file.write_all(&zip(files)).unwrap();
    Pack::open(file.path())
}

fn refusal(files: &[(&str, &[u8])]) -> String {
    match open(files) {
        Err(PackError::Coffee(why)) => why,
        Err(other) => panic!("{other}"),
        Ok(_) => panic!("it opened"),
    }
}

fn load(pack: &Pack) -> Post {
    let mut macros = Macros::standard();
    let (properties, _) = read_properties(pack, &mut macros);
    load_post(pack, "", &properties, &macros, &GameInputs::default())
}

fn drawn(post: &Post) -> Vec<&str> {
    post.programs.iter().map(|p| p.name.as_str()).collect()
}

#[test]
fn a_coffee_pack_loads_as_a_classic_one() {
    let blended = composite(
        "blur",
        FRAGMENT,
        r#", "render": { "blend": ["SRC_ALPHA", "ONE", "ONE", "ZERO"] }"#,
    );
    let pack = open(&[
        ("coffee.json", MANIFEST.as_bytes()),
        ("materials/post/blur.material.moka", &blended),
        ("data/shaders.properties", b"sun=false"),
        ("data/lang/en_US.lang", b"option.WARM=Warm"),
        ("textures/noise.png", b"png"),
        ("LICENSE", b"text"),
    ])
    .unwrap();
    let post = load(&pack);
    assert_eq!(post.skipped, []);
    assert_eq!(drawn(&post), ["composite"]);
    assert!(post.programs[0].blend.is_some());
    assert_eq!(pack.read("textures/noise.png").unwrap(), b"png");
    assert_eq!(pack.list("lang"), ["en_US.lang"]);
    assert!(!pack.exists("LICENSE"));
    // Variants are profiles, over the pack's own properties.
    let (properties, _) = read_properties(&pack, &mut Macros::standard());
    assert_eq!(properties.get("sun"), Some("false"));
    assert_eq!(pack.variant_for("adreno (tm) 618"), Some("light"));
    assert_eq!(pack.variant_for("Mali-G57 MC2"), Some("light"));
    assert_eq!(pack.variant_for("Adreno (TM) 740"), None);
    let light = crate::Values::profile(&properties, "light").unwrap();
    let look = light.apply(LOOK);
    assert!(look.contains("//#define WARM") || look.contains("// #define WARM"));
    assert!(look.contains("#define STEPS 2"));
}

#[test]
fn a_program_that_fails_draws_with_its_fallback() {
    let files = |first: &[u8], second: &[u8]| {
        open(&[
            ("coffee.json", MANIFEST.as_bytes()),
            ("materials/a.material.moka", first),
            ("materials/b.material.moka", second),
        ])
        .unwrap()
    };
    let simple = composite("simple", FRAGMENT, "");
    let broken = composite("full", BROKEN, r#", "fallback": "simple""#);
    let post = load(&files(&broken, &simple));
    assert_eq!(drawn(&post), ["composite"]);
    assert_eq!(post.skipped, []);
    assert!(
        post.notes
            .contains(&"composite: draws with its fallback `simple`".to_owned())
    );
    // One that needs what the game lacks never gets to fail.
    let needy = r#", "fallback": "simple", "requires": ["SSBO", "NO_SUCH_FEATURE"]"#;
    let post = load(&files(&composite("full", FRAGMENT, needy), &simple));
    assert_eq!(drawn(&post), ["composite"]);
    assert!(post.notes[0].contains("NO_SUCH_FEATURE") && post.notes[0].contains("simple"));
    // The last one failing too leaves the program out, as a classic pack's.
    let post = load(&files(&broken, &composite("simple", BROKEN, "")));
    assert_eq!(drawn(&post), Vec::<&str>::new());
    assert_eq!(post.skipped.len(), 1);
}

#[test]
fn a_pack_with_a_wrong_file_is_refused_with_why() {
    let manifest = ("coffee.json", MANIFEST.as_bytes());
    let good = composite("a", FRAGMENT, "");
    let mut damaged = good.clone();
    *damaged.last_mut().unwrap() ^= 1;
    let one = |file: &[u8]| refusal(&[manifest, ("materials/a.material.moka", file)]);
    assert!(one(&damaged).contains("materials/a.material.moka is damaged"));
    assert!(one(&good[..good.len() / 2]).contains("a.material.moka"));
    assert!(refusal(&[("materials/a.material.moka", &good)]).contains("coffee.json"));
    assert!(refusal(&[manifest]).contains("no materials"));
    let later = MANIFEST.replace(r#""format": 1,"#, r#""format": 1, "interface": 1000,"#);
    let later = refusal(&[("coffee.json", later.as_bytes())]);
    assert!(later.contains("newer Starling"));
    let outside = material(
        r#"{ "format": 1, "name": "a", "program": "final", "stages": { "compute": "../a.csh" } }"#,
        &[("../a.csh", "")],
    );
    assert!(one(&outside).contains("not a path in the pack"));
    let two = |a: &[u8], b: &[u8]| {
        refusal(&[
            manifest,
            ("materials/a.material.moka", a),
            ("materials/b.material.moka", b),
        ])
    };
    assert!(two(&good, &composite("b", FRAGMENT, "")).contains("two materials are of program"));
    let round =
        |name: &str, to: &str| composite(name, FRAGMENT, &format!(r#", "fallback": "{to}""#));
    assert!(two(&round("a", "b"), &round("b", "a")).contains("lead back"));
    assert!(one(&round("a", "gone")).contains("missing"));
}

/// `mediump` reaches the GPU's code, on what it touches alone, and only from a `.coffee`.
#[test]
fn half_precision_is_followed_in_a_coffee_pack_alone() {
    // The ids decorated `RelaxedPrecision`, by the operation that makes them.
    fn relaxed(pack: &Pack) -> Vec<u16> {
        let post = load(pack);
        let program = post.programs[0].program.as_ref().unwrap();
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&program.fragment)
        .unwrap();
        let options = naga::back::spv::Options::default();
        let words = naga::back::spv::write_vec(&program.fragment, &info, &options, None).unwrap();
        let (mut ids, mut made, mut at) = (Vec::new(), Vec::new(), 5);
        while at < words.len() {
            let (op, size) = (words[at] as u16, (words[at] >> 16) as usize);
            // OpDecorate <id> RelaxedPrecision
            if op == 71 && words[at + 2] == 0 {
                ids.push(words[at + 1]);
            }
            // OpVariable, OpLoad, OpFAdd, OpFMul, OpVectorTimesScalar: type, then id.
            if [59, 61, 129, 133, 142].contains(&op) && ids.contains(&words[at + 2]) {
                made.push(op);
            }
            at += size;
        }
        assert_eq!(made.len(), ids.len(), "{ids:?}");
        made
    }
    let fragment = |precision: &str| {
        format!(
            "#version 120\nuniform sampler2D colortex0;\nvarying vec2 uv;\nvoid main() {{\n\
             {precision} vec4 color = texture2D(colortex0, uv * 2.0);\n\
             color = color * color + vec4(1.0);\n\
             gl_FragData[0] = color; }}\n"
        )
    };
    let coffee = |precision: &str| {
        let composite = composite("composite", &fragment(precision), "");
        open(&[
            ("coffee.json", MANIFEST.as_bytes()),
            ("materials/composite.material.moka", &composite),
        ])
        .unwrap()
    };
    // The variable, its three loads, the product and the sum; not `uv * 2.0`.
    let mut half = relaxed(&coffee("mediump"));
    half.sort_unstable();
    assert_eq!(half, [59, 61, 61, 61, 129, 133]);
    assert!(relaxed(&coffee("highp")).is_empty());
    let classic = Pack::from_zip_bytes(
        "classic.zip",
        zip(&[
            ("shaders/composite.vsh", VERTEX),
            ("shaders/composite.fsh", &fragment("mediump")),
        ]),
    )
    .unwrap();
    assert!(relaxed(&classic).is_empty());
}
