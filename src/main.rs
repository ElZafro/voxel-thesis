mod egui_integration;
pub mod model;
mod renderer;
pub mod svo;

use std::{
    sync::Arc,
    time::{Duration, Instant},
};

use color_eyre::Result;
use egui::{FontData, FontDefinitions, FontFamily};
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowAttributes, WindowId},
};

use renderer::Renderer;

#[derive(Default)]
struct App {
    state: Option<State>,
}

#[derive(Default)]
struct InputState {
    forward: bool,
    backward: bool,
    left: bool,
    right: bool,
    up: bool,
    down: bool,

    turn_left: bool,
    turn_right: bool,
}

#[derive(Default, Debug, PartialEq, Eq, Clone, Copy)]
pub enum RenderTechnique {
    #[default]
    UniformGridRayMarching,
    SvoRayMarching,
}

struct State {
    window: Window,
    vulkan: Renderer,
    egui: egui::Context,
    last_frame: (Instant, u64),
    pixels_per_point: f32,

    last_update: Instant,
    input: InputState,

    pending_egui_events: Vec<egui::Event>,
    cursor_pos: winit::dpi::PhysicalPosition<f32>,

    ui: Ui,
    camera: Camera,
}

struct Camera {
    position: glam::Vec3,
    yaw: f32,
    pitch: f32,
}

#[derive(Default)]
struct Ui {
    avg_fps: f64,

    //Performance metrics
    gpu_work_time_ms: f32,   //Vulkan Query Timestamps
    cpu_update_time_ms: f32, //Camera & UI
    cpu_record_time_ms: f32, //Command buffer recording
    gpu_wait_time_ms: f32,   //Waiting for semaphores

    // Rendering Controls
    current_technique: RenderTechnique,
    shadows_enabled: bool,
    sun_direction_yaw: f32,   // Horizontal angle of the sun
    sun_direction_pitch: f32, // Vertical angle of the sun
    ray_march_steps: u32,
}

fn setup_egui_fonts(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();
    fonts.font_data.insert(
        "Iosevka".into(),
        Arc::new(FontData::from_static(include_bytes!(
            "../fonts/iosevka.ttf"
        ))),
    );
    fonts
        .families
        .entry(egui::FontFamily::Monospace)
        .or_insert_with(Vec::new)
        .insert(0, "Iosevka".to_string());

    fonts
        .families
        .insert(FontFamily::Monospace, ["Iosevka".into()].into());
    fonts
        .families
        .insert(FontFamily::Proportional, ["Iosevka".into()].into());

    ctx.set_fonts(fonts);

    let zoom = 2.4;
    ctx.style_mut(|style| {
        style.text_styles().into_iter().for_each(|x| {
            style.text_styles.entry(x).and_modify(|y| y.size *= zoom);
        });
    });
}

impl State {
    fn new(event_loop: &ActiveEventLoop) -> Self {
        let window = event_loop
            .create_window(WindowAttributes::default().with_title("Vulkan Engine"))
            .expect("could not create the window!");

        let egui = egui::Context::default();
        setup_egui_fonts(&egui);

        let physical_size = window.inner_size();
        let scale_factor = window.scale_factor() as f32;

        let mut raw_input = egui::RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::Vec2::new(
                    physical_size.width as f32 / scale_factor,
                    physical_size.height as f32 / scale_factor,
                ),
            )),

            time: Some(0.0),
            ..Default::default()
        };

        let full_output = egui.run(raw_input.take(), |ctx| {
            egui::CentralPanel::default().show(ctx, |ui| {
                ui.label(egui::RichText::new("Vulkan Engine"));
            });
        });

        let (_texture_id, font_image_delta) = full_output.textures_delta.set.first().unwrap();
        let font_image = match font_image_delta.image {
            egui::ImageData::Font(ref f) => f,
            _ => panic!(),
        };

        let vulkan = Renderer::new(&window, font_image).unwrap();

        Self {
            input: InputState::default(),
            last_update: Instant::now(),
            pending_egui_events: Vec::new(),
            last_frame: (Instant::now(), vulkan.current_timeline_value),
            vulkan,
            window,
            egui,
            cursor_pos: Default::default(),
            pixels_per_point: 1.0,

            camera: Camera {
                yaw: 120.0f32.to_radians(),
                pitch: 0.0,
                position: glam::vec3(1.0, 1.0, -1.0),
            },
            ui: Ui {
                current_technique: RenderTechnique::UniformGridRayMarching,
                shadows_enabled: true,
                sun_direction_yaw: 45.0,
                sun_direction_pitch: 30.0,
                ray_march_steps: 1024,
                ..Default::default()
            },
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        self.state = Some(State::new(event_loop));
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(ref mut state) = self.state {
            state.window.request_redraw();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        _window_id: WindowId,
        event: WindowEvent,
    ) {
        if let Some(ref mut state) = self.state {
            match event {
                WindowEvent::Resized(size) => {
                    state.vulkan.resize(size.width, size.height).unwrap();
                }

                WindowEvent::MouseInput {
                    button, state: st, ..
                } => {
                    state.pending_egui_events.push(egui::Event::PointerButton {
                        button: match button {
                            winit::event::MouseButton::Left => egui::PointerButton::Primary,
                            winit::event::MouseButton::Right => egui::PointerButton::Secondary,
                            _ => unreachable!("unsupported mouse button!"),
                        },
                        modifiers: egui::Modifiers::default(),
                        pos: egui::Pos2::new(state.cursor_pos.x, state.cursor_pos.y),
                        pressed: st.is_pressed(),
                    });
                }

                WindowEvent::CursorMoved { position, .. } => {
                    state.cursor_pos = winit::dpi::PhysicalPosition {
                        x: position.x as f32,
                        y: position.y as f32,
                    };

                    state
                        .pending_egui_events
                        .push(egui::Event::PointerMoved(egui::pos2(
                            state.cursor_pos.x,
                            state.cursor_pos.y,
                        )));
                }

                WindowEvent::RedrawRequested => {
                    let frame_start = Instant::now();

                    let dt = state.last_update.elapsed().as_secs_f32();
                    state.last_update = Instant::now();

                    let forwards = glam::vec3(
                        state.camera.yaw.cos() * state.camera.pitch.cos(),
                        state.camera.pitch.sin(),
                        state.camera.yaw.sin() * state.camera.pitch.cos(),
                    )
                    .normalize();
                    let right = forwards.cross(glam::Vec3::Y).normalize();

                    let camera_speed = 50.0;

                    if state.input.forward {
                        state.camera.position += forwards * camera_speed * dt;
                    }
                    if state.input.backward {
                        state.camera.position -= forwards * camera_speed * dt;
                    }
                    if state.input.left {
                        state.camera.position -= right * camera_speed * dt;
                    }
                    if state.input.right {
                        state.camera.position += right * camera_speed * dt;
                    }

                    let rotation_speed = 1.5f32;

                    if state.input.turn_left {
                        state.camera.yaw -= rotation_speed * dt;
                    }
                    if state.input.turn_right {
                        state.camera.yaw += rotation_speed * dt;
                    }
                    if state.input.up {
                        state.camera.pitch += rotation_speed * dt;
                    }
                    if state.input.down {
                        state.camera.pitch -= rotation_speed * dt;
                    }

                    // Clamp pitch to prevent flipping
                    state.camera.pitch = state
                        .camera
                        .pitch
                        .clamp(-89.0f32.to_radians(), 89.0f32.to_radians());

                    let physical_size = state.window.inner_size();
                    let scale_factor = state.pixels_per_point;

                    let raw_input = egui::RawInput {
                        screen_rect: Some(egui::Rect::from_min_size(
                            egui::Pos2::ZERO,
                            egui::vec2(
                                physical_size.width as f32 / scale_factor,
                                physical_size.height as f32 / scale_factor,
                            ),
                        )),
                        events: std::mem::take(&mut state.pending_egui_events),
                        time: None,
                        ..Default::default()
                    };

                    let full_output = state.egui.run(raw_input, |ctx| {
                        let camera_pos = &state.camera.position;
                        let state = &mut state.ui;
                        egui::Window::new("Control Panel")
                            .title_bar(false)
                            .default_height(600.0)
                            .default_width(600.0)
                            .frame(egui::Frame::window(&ctx.style()).inner_margin(8.0))
                            .show(ctx, |ui| {
                                egui::ScrollArea::new([true, true])
                                    .auto_shrink([false, false])
                                    .show(ui, |ui| {
                                        ui.collapsing("Performance", |ui| {
                                            let total_cpu_work =
                                                state.cpu_update_time_ms + state.cpu_record_time_ms;

                                            ui.label("CPU Breakdown:");
                                            ui.label(format!(
                                                "  Update: {:.3} ms",
                                                state.cpu_update_time_ms
                                            ));
                                            ui.label(format!(
                                                "  Record CB: {:.3} ms",
                                                state.cpu_record_time_ms
                                            ));
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "  Total CPU Work: {total_cpu_work:.3} ms",
                                                ))
                                                .strong(),
                                            );
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "  Stalled: {:.3} ms",
                                                    state.gpu_wait_time_ms
                                                ))
                                                .color(egui::Color32::LIGHT_RED),
                                            );

                                            ui.separator();
                                            ui.label("GPU:");
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "  Execution Time: {:.3} ms",
                                                    state.gpu_work_time_ms
                                                ))
                                                .strong()
                                                .color(egui::Color32::LIGHT_YELLOW),
                                            );
                                        });

                                        ui.separator();

                                        ui.collapsing("Rendering Controls", |ui| {
                                            ui.label("Rendering Technique");
                                            ui.radio_value(
                                                &mut state.current_technique,
                                                RenderTechnique::UniformGridRayMarching,
                                                "Uniform Grid Ray Marching",
                                            );
                                            ui.radio_value(
                                                &mut state.current_technique,
                                                RenderTechnique::SvoRayMarching,
                                                "SVO Ray Marching",
                                            );

                                            ui.separator();

                                            ui.checkbox(
                                                &mut state.shadows_enabled,
                                                "Enable Hard Shadows",
                                            );

                                            ui.separator();
                                            ui.spacing_mut().slider_width = 300.0;
                                            ui.label("Push Constants");
                                            ui.add(
                                                egui::Slider::new(
                                                    &mut state.ray_march_steps,
                                                    1..=(1 << 13),
                                                )
                                                .text("Ray March Steps"),
                                            );
                                            ui.label("Sun Direction");
                                            ui.add(
                                                egui::Slider::new(
                                                    &mut state.sun_direction_yaw,
                                                    -180.0..=180.0,
                                                )
                                                .text("Yaw"),
                                            );
                                            ui.add(
                                                egui::Slider::new(
                                                    &mut state.sun_direction_pitch,
                                                    0.0..=90.0,
                                                )
                                                .text("Pitch"),
                                            );
                                        });

                                        ui.separator();

                                        ui.collapsing("Scene Info", |ui| {
                                            ui.label(format!(
                                                "Camera Pos: {:.1}, {:.1}, {:.1}",
                                                camera_pos.x, camera_pos.y, camera_pos.z
                                            ));

                                            ui.separator();
                                        });
                                    });
                            });
                    });

                    let textures_delta = full_output.textures_delta;
                    if !textures_delta.set.is_empty() {
                        state.vulkan.update_egui_textures(&textures_delta);
                    }

                    let clipped_primitives = state
                        .egui
                        .tessellate(full_output.shapes, full_output.pixels_per_point);

                    let cpu_update_time_ms = frame_start.elapsed().as_secs_f32() * 1000.0;

                    state.window.pre_present_notify();
                    let timings = state
                        .vulkan
                        .render_compute(
                            &clipped_primitives,
                            state.camera.position,
                            forwards,
                            &state.ui,
                        )
                        .expect("failed to render a frame!");

                    if state.last_frame.0.elapsed() > Duration::from_millis(250) {
                        state.ui.avg_fps =
                            4.0 * (state.vulkan.current_timeline_value - state.last_frame.1) as f64;
                        state.last_frame.0 = Instant::now();
                        state.last_frame.1 = state.vulkan.current_timeline_value;

                        state.ui.cpu_update_time_ms = cpu_update_time_ms;
                        state.ui.cpu_record_time_ms = timings.cpu_record_ms;
                        state.ui.gpu_wait_time_ms = timings.gpu_wait_ms;
                        state.ui.gpu_work_time_ms = timings.gpu_exec_ms;
                    }
                }

                WindowEvent::KeyboardInput {
                    event,
                    is_synthetic,
                    ..
                } if !is_synthetic => {
                    if let Some(ref mut state) = self.state {
                        match event.physical_key {
                            PhysicalKey::Code(KeyCode::Escape) => {
                                self.state.take();
                                event_loop.exit();
                            }
                            PhysicalKey::Code(KeyCode::KeyW) => {
                                state.input.forward = event.state.is_pressed()
                            }
                            PhysicalKey::Code(KeyCode::KeyS) => {
                                state.input.backward = event.state.is_pressed()
                            }
                            PhysicalKey::Code(KeyCode::KeyA) => {
                                state.input.left = event.state.is_pressed()
                            }
                            PhysicalKey::Code(KeyCode::KeyD) => {
                                state.input.right = event.state.is_pressed()
                            }
                            PhysicalKey::Code(KeyCode::Space) => {
                                state.input.up = event.state.is_pressed();
                            }
                            PhysicalKey::Code(KeyCode::ShiftLeft)
                            | PhysicalKey::Code(KeyCode::ShiftRight) => {
                                state.input.down = event.state.is_pressed();
                            }
                            PhysicalKey::Code(KeyCode::KeyQ) => {
                                state.input.turn_left = event.state.is_pressed();
                            }
                            PhysicalKey::Code(KeyCode::KeyE) => {
                                state.input.turn_right = event.state.is_pressed();
                            }
                            _ => {}
                        };
                    }
                }
                WindowEvent::CloseRequested => {
                    self.state.take();
                    event_loop.exit();
                }
                _ => (),
            }
        }
    }
}

fn main() -> Result<()> {
    color_eyre::install()?;

    env_logger::builder()
        .filter_level(log::LevelFilter::Info)
        .format_timestamp_millis()
        .init();

    let mut app = App::default();
    let event_loop = EventLoop::new().unwrap();

    event_loop.set_control_flow(winit::event_loop::ControlFlow::Poll);
    event_loop.run_app(&mut app).unwrap();

    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::model::iterate_vox_tree;

    #[test]
    fn small_dragon() -> color_eyre::Result<()> {
        let small = dot_vox::load("./models/small_dragon.vox").unwrap();

        dbg!(small.scenes);

        let model = small.models.first().unwrap();
        dbg!(model.num_vox_bytes());
        dbg!(model.size);
        dbg!(&model.voxels);

        Ok(())
    }
    #[test]
    fn medium_dragon() -> color_eyre::Result<()> {
        let medium = dot_vox::load("./models/medium_dragon.vox").unwrap();

        dbg!(&medium.scenes.len());
        dbg!(&medium.models.len());

        let (min_bounds, max_bounds) = crate::model::calculate_model_bounds(&medium)?;
        println!("World bounds: min={:?}, max={:?}", min_bounds, max_bounds);

        let world_size = max_bounds - min_bounds + glam::IVec3::ONE;
        let padding = glam::IVec3::ZERO;
        let padded_size = world_size + padding * 2;

        println!(
            "World size: {:?}, Padded size: {:?}",
            world_size, padded_size
        );

        let mut world =
            vec![0u8; padded_size.z as usize * padded_size.y as usize * padded_size.x as usize];
        let world_offset = -min_bounds + padding;

        iterate_vox_tree(&medium, |model, position, rotation| {
            println!(
                "Processing model at position: {:?}, rotation: {:?}",
                position, rotation
            );

            for voxel in &model.voxels {
                let local_voxel_pos =
                    glam::Vec3::new(voxel.x as f32, voxel.y as f32, voxel.z as f32);

                let rotation_matrix = glam::Mat3::from_cols_array_2d(&rotation.to_cols_array_2d());
                let rotated_pos = rotation_matrix * local_voxel_pos;

                let world_pos = glam::IVec3::new(
                    (rotated_pos.x + position.x as f32).round() as i32,
                    (rotated_pos.y + position.y as f32).round() as i32,
                    (rotated_pos.z + position.z as f32).round() as i32,
                );

                let array_pos = world_pos + world_offset;

                if array_pos.x >= 0
                    && array_pos.x < padded_size.x
                    && array_pos.y >= 0
                    && array_pos.y < padded_size.y
                    && array_pos.z >= 0
                    && array_pos.z < padded_size.z
                {
                    world[array_pos.x as usize
                        + (array_pos.y * padded_size.x) as usize
                        + (array_pos.z * padded_size.x * padded_size.y) as usize] = 1;
                } else {
                    panic!(
                        "Voxel position out of bounds: array_pos={:?}, padded_size={:?}
                        [VOXEL] local: ({},{},{}) -> world: ({},{},{}) -> array: ({},{},{})",
                        array_pos,
                        padded_size,
                        voxel.x,
                        voxel.y,
                        voxel.z,
                        world_pos.x,
                        world_pos.y,
                        world_pos.z,
                        array_pos.x,
                        array_pos.y,
                        array_pos.z
                    );
                }
            }
        })?;

        let voxel_count = world.iter().filter(|&&x| x != 0).count();
        println!("Total voxels placed in world: {}", voxel_count);
        let voxel_count = medium.models.iter().map(|x| x.voxels.len()).sum::<usize>();
        println!("Total voxels defined in file: {}", voxel_count);
        println!(
            "World array dimensions: {}x{}x{}",
            padded_size.x, padded_size.y, padded_size.z
        );

        Ok(())
    }
}
