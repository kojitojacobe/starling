//! The frame made by depth against the real frame halfway, of a small scene ray traced here.
use super::Camera;
use super::depth_warp::DepthWarp;
use glam::{DMat4, DVec3, DVec4, Mat4, dvec3};

const SIZE: [u32; 2] = [320, 180];
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// A camera: where it is and how far it is turned.
#[derive(Clone, Copy)]
struct Pose {
    at: DVec3,
    turn: f64,
}

impl Pose {
    fn view_proj(self) -> DMat4 {
        // The game's: reversed depth.
        let aspect = f64::from(SIZE[0]) / f64::from(SIZE[1]);
        DMat4::perspective_rh(1.2, aspect, 512.0, 0.05) * DMat4::from_rotation_y(self.turn)
    }

    fn halfway(self, to: Self) -> Self {
        Self {
            at: self.at.lerp(to.at, 0.5),
            turn: (self.turn + to.turn) / 2.0,
        }
    }

    /// What it sees: the colours and the depths. A post stands before a wall.
    fn picture(self) -> (Vec<u8>, Vec<f32>) {
        let (clip, world) = (self.view_proj(), self.view_proj().inverse());
        let (mut colours, mut depths) = (Vec::new(), Vec::new());
        for (y, x) in (0..SIZE[1]).flat_map(|y| (0..SIZE[0]).map(move |x| (y, x))) {
            let ndc = |v: u32, size: u32| (f64::from(v) + 0.5) / f64::from(size) * 2.0 - 1.0;
            let far = world * DVec4::new(ndc(x, SIZE[0]), -ndc(y, SIZE[1]), 0.5, 1.0);
            let ray = far.truncate() / far.w;
            let hit = |z: f64| self.at + ray * ((z - self.at.z) / ray.z);
            let post = hit(-5.0);
            let (point, tint) = if post.x.abs() < 0.8 {
                (post, dvec3(1.0, 0.55, 0.3))
            } else {
                (hit(-16.0), dvec3(0.4, 0.7, 1.0))
            };
            let wave = 0.55 + 0.4 * (point.x * 2.6).sin() * (point.y * 2.6).cos();
            let colour = tint * wave * 255.0;
            colours.extend([colour.x as u8, colour.y as u8, colour.z as u8, 255]);
            let seen = clip * (point - self.at).extend(1.0);
            depths.push((seen.z / seen.w) as f32);
        }
        (colours, depths)
    }
}

fn texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    format: wgpu::TextureFormat,
    texels: &[u8],
) -> wgpu::Texture {
    use wgpu::util::DeviceExt;
    device.create_texture_with_data(
        queue,
        &wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: SIZE[0],
                height: SIZE[1],
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        texels,
    )
}

/// The mean difference of two pictures' colours, of 255.
fn difference(a: &[u8], b: &[u8]) -> f64 {
    let sum: f64 = a
        .iter()
        .zip(b)
        .map(|(a, b)| f64::from(a.abs_diff(*b)))
        .sum();
    sum / a.len() as f64
}

/// The frame made between two poses and the real pictures of the way: before, halfway, now.
fn made(before: Pose, now: Pose) -> Option<(Vec<u8>, [Vec<u8>; 3])> {
    let adapter = crate::gfx::test_gpu::adapter()?;
    let (device, queue) = crate::gfx::test_gpu::device(&adapter);
    let post = crate::gfx::world_post::Post::new(&device, FORMAT, "");
    let mut warp = DepthWarp::new(&device, SIZE, FORMAT, |view| post.bind(&device, view));
    let onto = texture(
        &device,
        &queue,
        FORMAT,
        &vec![0; (SIZE[0] * SIZE[1] * 4) as usize],
    );
    let mut last: Option<Pose> = None;
    for pose in [before, now] {
        let (colours, depths) = pose.picture();
        let world = texture(&device, &queue, FORMAT, &colours);
        let depth = texture(
            &device,
            &queue,
            wgpu::TextureFormat::R32Float,
            bytemuck::cast_slice(&depths),
        );
        let camera = Camera {
            jittered: Mat4::IDENTITY,
            view_proj: Mat4::IDENTITY,
            depth: depth.create_view(&Default::default()),
            render_size: SIZE,
            jitter: [0.0; 2],
            reproject: last.map(|l| {
                let (then, this) = (l.view_proj(), pose.view_proj());
                crate::gfx::world_post::reprojection(then, l.at, this, pose.at).as_mat4()
            }),
            near: 0.05,
            far: 512.0,
            fov_y: 1.2,
        };
        let mut encoder = device.create_command_encoder(&Default::default());
        let source = post.bind(&device, &world.create_view(&Default::default()));
        post.finish_with(&mut encoder, warp.world(), &source, None);
        let view = onto.create_view(&Default::default());
        let drawn = warp.draw(&device, &queue, &mut encoder, &view, &camera, None);
        assert_eq!(drawn, last.is_some(), "a frame is made once there are two");
        warp.next();
        queue.submit([encoder.finish()]);
        last = Some(pose);
    }
    let pixels = super::optical_flow::tests::read(&device, &queue, &onto, 4);
    Some((
        pixels,
        [before, before.halfway(now), now].map(|p| p.picture().0),
    ))
}

#[test]
fn a_frame_made_by_depth_is_the_one_halfway() {
    let _gpu = crate::gfx::test_gpu::lock();
    let still = Pose {
        at: dvec3(0.3, 0.2, 0.0),
        turn: 0.05,
    };
    let walked = Pose {
        at: dvec3(0.7, 0.2, -0.3),
        ..still
    };
    let turned = Pose {
        turn: 0.13,
        ..still
    };
    for (name, now) in [("walked", walked), ("turned", turned)] {
        let Some((made, [before, halfway, after])) = made(still, now) else {
            return;
        };
        if let Some(dir) = std::env::var_os("SUNRISE_DEPTH_WARP_PICTURES") {
            for (which, pixels) in [
                ("before", &before),
                ("halfway", &halfway),
                ("made", &made),
                ("now", &after),
            ] {
                std::fs::write(
                    std::path::Path::new(&dir).join(format!("{name}-{which}.rgba")),
                    pixels,
                )
                .unwrap();
            }
        }
        let (off, shown_twice) = (difference(&made, &halfway), difference(&after, &halfway));
        println!("{name}: made {off:.2}, the real frame again {shown_twice:.2}");
        assert!(off * 4.0 < shown_twice, "{name}: {off} of {shown_twice}");
    }
    // A camera that doesn't move makes the same frame again.
    let Some((made, [_, halfway, _])) = made(still, still) else {
        return;
    };
    assert!(difference(&made, &halfway) < 0.5);
}
