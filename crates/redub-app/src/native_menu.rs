use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver};

use muda::accelerator::{Accelerator, Code, Modifiers};
use muda::{
    CheckMenuItem, IsMenuItem, Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem, Submenu,
};
use redub_export::VideoProcessingMode;
use tracing::warn;

use crate::app::{MenuCommand, PreviewLayoutMode, PreviewZoom};

pub(crate) struct NativeMenuState<'a> {
    pub is_loaded: bool,
    pub can_export: bool,
    pub has_selection: bool,
    pub delete_label: String,
    pub can_undo: bool,
    pub can_redo: bool,
    pub undo_label: String,
    pub redo_label: String,
    pub keyboard_focus: bool,
    pub can_scan: bool,
    pub preview_layout: PreviewLayoutMode,
    pub preview_zoom: PreviewZoom,
    pub show_inspector: bool,
    pub processing_mode: VideoProcessingMode,
    pub recent_files: &'a [PathBuf],
    pub recent_projects: &'a [PathBuf],
}

#[derive(PartialEq)]
struct CachedSyncState {
    is_loaded: bool,
    can_export: bool,
    has_selection: bool,
    delete_label: String,
    undo_enabled: bool,
    redo_enabled: bool,
    undo_label: String,
    redo_label: String,
    can_scan: bool,
}

pub(crate) struct NativeMenu {
    _menu: Menu,
    rx: Receiver<MenuEvent>,
    commands: HashMap<MenuId, MenuCommand>,

    // Items whose enabled/label/checked state changes at runtime
    append_video: MenuItem,
    save_project: MenuItem,
    save_project_as: MenuItem,
    export_video: MenuItem,
    recent_files_submenu: Submenu,
    recent_projects_submenu: Submenu,

    undo: MenuItem,
    redo: MenuItem,
    mark_in: MenuItem,
    mark_out: MenuItem,
    clear_selection: MenuItem,
    split_at_playhead: MenuItem,
    delete_selection: MenuItem,
    trim_to_selection: MenuItem,
    reset_timeline: MenuItem,

    layout_dual: CheckMenuItem,
    layout_source: CheckMenuItem,
    layout_output: CheckMenuItem,
    layout_split: CheckMenuItem,
    zoom_fit: CheckMenuItem,
    zoom_50: CheckMenuItem,
    zoom_100: CheckMenuItem,
    zoom_200: CheckMenuItem,
    show_inspector: CheckMenuItem,

    mode_direct: CheckMenuItem,
    mode_smart: CheckMenuItem,
    mode_full: CheckMenuItem,
    save_snapshot: MenuItem,

    save_script: MenuItem,
    scan_packet_index: MenuItem,

    cached_recent_files: Vec<PathBuf>,
    cached_recent_projects: Vec<PathBuf>,
    last_state: Option<CachedSyncState>,
}

fn cmd_accel(shift: bool, key: Code) -> Accelerator {
    let mods = if shift {
        Modifiers::SUPER | Modifiers::SHIFT
    } else {
        Modifiers::SUPER
    };
    Accelerator::new(Some(mods), key)
}

fn append_all(submenu: &Submenu, items: &[&dyn IsMenuItem]) -> bool {
    for item in items {
        if let Err(err) = submenu.append(*item) {
            warn!("Failed to append macOS menu item: {err}");
            return false;
        }
    }
    true
}

fn populate_recent_submenu(submenu: &Submenu, paths: &[PathBuf], id_prefix: &str, empty_label: &str) {
    while submenu.remove_at(0).is_some() {}
    if paths.is_empty() {
        let empty = MenuItem::new(empty_label, false, None);
        if let Err(err) = submenu.append(&empty) {
            warn!("Failed to append empty recent menu placeholder: {err}");
        }
        return;
    }
    for (idx, path) in paths.iter().enumerate() {
        let id = format!("{id_prefix}:{idx}");
        let item = MenuItem::with_id(id, path.display().to_string(), true, None);
        if let Err(err) = submenu.append(&item) {
            warn!("Failed to append recent menu item: {err}");
        }
    }
}

fn add_item(
    commands: &mut HashMap<MenuId, MenuCommand>,
    text: &str,
    enabled: bool,
    accel: Option<Accelerator>,
    cmd: MenuCommand,
) -> MenuItem {
    let item = MenuItem::new(text, enabled, accel);
    commands.insert(item.id().clone(), cmd);
    item
}

fn add_check(
    commands: &mut HashMap<MenuId, MenuCommand>,
    text: &str,
    checked: bool,
    cmd: MenuCommand,
) -> CheckMenuItem {
    let item = CheckMenuItem::new(text, true, checked, None);
    commands.insert(item.id().clone(), cmd);
    item
}

impl NativeMenu {
    pub fn new(ctx: &egui::Context) -> Option<Self> {
        let menu = Menu::new();
        let mut commands = HashMap::new();

        // App menu
        let app_menu = Submenu::new("CutDub", true);
        let app_about = add_item(&mut commands, "About CutDub", true, None, MenuCommand::ShowAbout);
        let app_settings = add_item(
            &mut commands,
            "Settings…",
            true,
            Some(cmd_accel(false, Code::Comma)),
            MenuCommand::ShowSettings,
        );
        let app_quit = add_item(
            &mut commands,
            "Quit CutDub",
            true,
            Some(cmd_accel(false, Code::KeyQ)),
            MenuCommand::Quit,
        );
        if !append_all(
            &app_menu,
            &[
                &app_about,
                &PredefinedMenuItem::separator(),
                &app_settings,
                &PredefinedMenuItem::separator(),
                &PredefinedMenuItem::services(None),
                &PredefinedMenuItem::separator(),
                &PredefinedMenuItem::hide(None),
                &PredefinedMenuItem::hide_others(None),
                &PredefinedMenuItem::show_all(None),
                &PredefinedMenuItem::separator(),
                &app_quit,
            ],
        ) {
            return None;
        }

        // File menu
        let file_menu = Submenu::new("File", true);
        let open_video = add_item(
            &mut commands,
            "Open Video File…",
            true,
            Some(cmd_accel(false, Code::KeyO)),
            MenuCommand::OpenVideo,
        );
        let append_video = add_item(
            &mut commands,
            "Append Video Segment…",
            false,
            None,
            MenuCommand::AppendVideo,
        );
        let generate_sample = add_item(
            &mut commands,
            "Generate & Load Sample Test Video",
            true,
            None,
            MenuCommand::GenerateSample,
        );
        let recent_files_submenu = Submenu::new("Recent Files", true);
        populate_recent_submenu(&recent_files_submenu, &[], "recent_file", "No recent files");
        let load_project = add_item(
            &mut commands,
            "Load Project (.cutdub.json)…",
            true,
            None,
            MenuCommand::LoadProject,
        );
        let recent_projects_submenu = Submenu::new("Recent Projects", true);
        populate_recent_submenu(
            &recent_projects_submenu,
            &[],
            "recent_project",
            "No recent projects",
        );
        let save_project = add_item(
            &mut commands,
            "Save Project",
            false,
            Some(cmd_accel(false, Code::KeyS)),
            MenuCommand::SaveProject,
        );
        let save_project_as = add_item(
            &mut commands,
            "Save Project As (.cutdub.json)…",
            false,
            None,
            MenuCommand::SaveProjectAs,
        );
        let export_video = add_item(
            &mut commands,
            "Export Video…",
            false,
            Some(cmd_accel(false, Code::KeyE)),
            MenuCommand::Export,
        );
        if !append_all(
            &file_menu,
            &[
                &open_video,
                &append_video,
                &generate_sample,
                &PredefinedMenuItem::separator(),
                &recent_files_submenu,
                &PredefinedMenuItem::separator(),
                &load_project,
                &recent_projects_submenu,
                &save_project,
                &save_project_as,
                &PredefinedMenuItem::separator(),
                &export_video,
            ],
        ) {
            return None;
        }

        // Edit menu
        let edit_menu = Submenu::new("Edit", true);
        let undo = add_item(
            &mut commands,
            "Undo",
            false,
            Some(cmd_accel(false, Code::KeyZ)),
            MenuCommand::Undo,
        );
        let redo = add_item(
            &mut commands,
            "Redo",
            false,
            Some(cmd_accel(true, Code::KeyZ)),
            MenuCommand::Redo,
        );
        let mark_in = add_item(
            &mut commands,
            "Set Selection Start (I / [)",
            false,
            None,
            MenuCommand::MarkIn,
        );
        let mark_out = add_item(
            &mut commands,
            "Set Selection End (O / ])",
            false,
            None,
            MenuCommand::MarkOut,
        );
        let clear_selection = add_item(
            &mut commands,
            "Clear Selection",
            false,
            None,
            MenuCommand::ClearSelection,
        );
        let split_at_playhead = add_item(
            &mut commands,
            "Split Segment at Playhead (S)",
            false,
            None,
            MenuCommand::SplitAtPlayhead,
        );
        let delete_selection = add_item(
            &mut commands,
            "Delete Selected Frames (⌫)",
            false,
            None,
            MenuCommand::DeleteSelection,
        );
        let trim_to_selection = add_item(
            &mut commands,
            "Trim Timeline to Selection",
            false,
            Some(cmd_accel(false, Code::KeyT)),
            MenuCommand::TrimToSelection,
        );
        let reset_timeline = add_item(
            &mut commands,
            "Reset Timeline to Full Source",
            false,
            None,
            MenuCommand::ResetTimeline,
        );
        if !append_all(
            &edit_menu,
            &[
                &undo,
                &redo,
                &PredefinedMenuItem::separator(),
                &mark_in,
                &mark_out,
                &clear_selection,
                &PredefinedMenuItem::separator(),
                &split_at_playhead,
                &delete_selection,
                &trim_to_selection,
                &reset_timeline,
            ],
        ) {
            return None;
        }

        // View menu
        let view_menu = Submenu::new("View", true);
        let layout_header = MenuItem::new("Preview Layout", false, None);
        let layout_dual = add_check(
            &mut commands,
            "Dual Preview (Source + Output)",
            true,
            MenuCommand::SetLayout(PreviewLayoutMode::DualSideBySide),
        );
        let layout_source = add_check(
            &mut commands,
            "Source Panel Only",
            false,
            MenuCommand::SetLayout(PreviewLayoutMode::SourceOnly),
        );
        let layout_output = add_check(
            &mut commands,
            "Output Panel Only",
            false,
            MenuCommand::SetLayout(PreviewLayoutMode::OutputOnly),
        );
        let layout_split = add_check(
            &mut commands,
            "A/B Split-Screen Wipe (Source | Output)",
            false,
            MenuCommand::SetLayout(PreviewLayoutMode::SplitWipe),
        );
        let zoom_header = MenuItem::new("Preview Zoom", false, None);
        let zoom_fit = add_check(
            &mut commands,
            "Fit to Panel",
            true,
            MenuCommand::SetZoom(PreviewZoom::FitToPanel),
        );
        let zoom_50 = add_check(
            &mut commands,
            "50%",
            false,
            MenuCommand::SetZoom(PreviewZoom::Scale(0.5)),
        );
        let zoom_100 = add_check(
            &mut commands,
            "100% (1:1)",
            false,
            MenuCommand::SetZoom(PreviewZoom::Scale(1.0)),
        );
        let zoom_200 = add_check(
            &mut commands,
            "200%",
            false,
            MenuCommand::SetZoom(PreviewZoom::Scale(2.0)),
        );
        let show_inspector = add_check(
            &mut commands,
            "Show Inspector Sidebar",
            true,
            MenuCommand::ToggleInspector,
        );
        if !append_all(
            &view_menu,
            &[
                &layout_header,
                &layout_dual,
                &layout_source,
                &layout_output,
                &layout_split,
                &PredefinedMenuItem::separator(),
                &zoom_header,
                &zoom_fit,
                &zoom_50,
                &zoom_100,
                &zoom_200,
                &PredefinedMenuItem::separator(),
                &show_inspector,
                &PredefinedMenuItem::separator(),
                &PredefinedMenuItem::fullscreen(None),
            ],
        ) {
            return None;
        }

        // Video menu
        let video_menu = Submenu::new("Video", true);
        let mode_direct = add_check(
            &mut commands,
            "Direct Stream Copy (Lossless Remux)",
            true,
            MenuCommand::SetProcessingMode(VideoProcessingMode::DirectStreamCopy),
        );
        let mode_smart = add_check(
            &mut commands,
            "Smart Cut (Re-encode GOP Boundary + Stream Copy)",
            false,
            MenuCommand::SetProcessingMode(VideoProcessingMode::SmartCopy),
        );
        let mode_full = add_check(
            &mut commands,
            "Full Processing Mode (Filters + Re-encode)",
            false,
            MenuCommand::SetProcessingMode(VideoProcessingMode::FullProcessing),
        );
        let show_filters = add_item(
            &mut commands,
            "Filters Pipeline…",
            true,
            Some(cmd_accel(false, Code::KeyF)),
            MenuCommand::ShowFilters,
        );
        let show_frame_rate = add_item(
            &mut commands,
            "Frame Rate, Slow Motion & AI Frame Gen…",
            true,
            Some(cmd_accel(false, Code::KeyR)),
            MenuCommand::ShowFrameRateDialog,
        );
        let save_snapshot = add_item(
            &mut commands,
            "Save Frame Snapshot (PNG/JPG)…",
            false,
            Some(cmd_accel(true, Code::KeyS)),
            MenuCommand::SaveSnapshot,
        );
        let export_settings = add_item(
            &mut commands,
            "Encoding & Export Settings…",
            true,
            None,
            MenuCommand::ShowExportSettings,
        );
        if !append_all(
            &video_menu,
            &[
                &mode_direct,
                &mode_smart,
                &mode_full,
                &PredefinedMenuItem::separator(),
                &show_filters,
                &show_frame_rate,
                &save_snapshot,
                &export_settings,
            ],
        ) {
            return None;
        }

        // Audio menu
        let audio_menu = Submenu::new("Audio", true);
        let audio_copy = add_item(
            &mut commands,
            "Set All Audio Streams to Direct Stream Copy",
            true,
            None,
            MenuCommand::AudioAllCopy,
        );
        let audio_aac = add_item(
            &mut commands,
            "Set All Audio Streams to AAC Re-encode (192 kbps)",
            true,
            None,
            MenuCommand::AudioAllAac192,
        );
        let audio_disable = add_item(
            &mut commands,
            "Disable All Audio Streams",
            true,
            None,
            MenuCommand::AudioAllDisable,
        );
        let audio_tracks = add_item(
            &mut commands,
            "Audio Tracks & Sync Delay…",
            true,
            None,
            MenuCommand::ShowAudioTracks,
        );
        if !append_all(
            &audio_menu,
            &[
                &audio_copy,
                &audio_aac,
                &audio_disable,
                &PredefinedMenuItem::separator(),
                &audio_tracks,
            ],
        ) {
            return None;
        }

        // Tools menu
        let tools_menu = Submenu::new("Tools", true);
        let goto_frame = add_item(
            &mut commands,
            "Go to Frame / Timestamp…",
            true,
            Some(cmd_accel(false, Code::KeyG)),
            MenuCommand::GotoFrame,
        );
        let show_batch = add_item(
            &mut commands,
            "Batch Processing Queue…",
            true,
            None,
            MenuCommand::ShowBatch,
        );
        let show_scene = add_item(
            &mut commands,
            "Scene Change & Black-Frame Detector…",
            true,
            None,
            MenuCommand::ShowSceneDetector,
        );
        let save_script = add_item(
            &mut commands,
            "Save Automation Script (.cutdub-script.json)…",
            false,
            None,
            MenuCommand::SaveAutomationScript,
        );
        let run_script = add_item(
            &mut commands,
            "Run Automation Script (.cutdub-script.json)…",
            true,
            None,
            MenuCommand::RunAutomationScript,
        );
        let show_settings = add_item(
            &mut commands,
            "Settings…",
            true,
            None,
            MenuCommand::ShowSettings,
        );
        let show_ffmpeg = add_item(
            &mut commands,
            "FFmpeg Capabilities & Cache Telemetry…",
            true,
            None,
            MenuCommand::ShowFfmpegInfo,
        );
        let scan_packet_index = add_item(
            &mut commands,
            "Scan Full Packet & Waveform Index (Background)",
            false,
            None,
            MenuCommand::ScanPacketIndex,
        );
        if !append_all(
            &tools_menu,
            &[
                &goto_frame,
                &show_batch,
                &show_scene,
                &PredefinedMenuItem::separator(),
                &save_script,
                &run_script,
                &PredefinedMenuItem::separator(),
                &show_settings,
                &show_ffmpeg,
                &scan_packet_index,
            ],
        ) {
            return None;
        }

        // Window menu
        let window_menu = Submenu::new("Window", true);
        if !append_all(
            &window_menu,
            &[
                &PredefinedMenuItem::minimize(None),
                &PredefinedMenuItem::maximize(None),
                &PredefinedMenuItem::separator(),
                &PredefinedMenuItem::bring_all_to_front(None),
            ],
        ) {
            return None;
        }

        // Help menu
        let help_menu = Submenu::new("Help", true);
        let help_shortcuts = add_item(
            &mut commands,
            "Keyboard Shortcuts Reference…",
            true,
            None,
            MenuCommand::ShowShortcuts,
        );
        let help_about = add_item(
            &mut commands,
            "About CutDub…",
            true,
            None,
            MenuCommand::ShowAbout,
        );
        if !append_all(&help_menu, &[&help_shortcuts, &help_about]) {
            return None;
        }

        for top in [
            &app_menu,
            &file_menu,
            &edit_menu,
            &view_menu,
            &video_menu,
            &audio_menu,
            &tools_menu,
            &window_menu,
            &help_menu,
        ] {
            if let Err(err) = menu.append(top) {
                warn!("Failed to append top-level macOS menu: {err}");
                return None;
            }
        }

        menu.init_for_nsapp();
        window_menu.set_as_windows_menu_for_nsapp();
        help_menu.set_as_help_menu_for_nsapp();

        let (tx, rx) = mpsc::channel();
        let repaint_ctx = ctx.clone();
        MenuEvent::set_event_handler(Some(move |event| {
            let _ = tx.send(event);
            repaint_ctx.request_repaint();
        }));

        Some(Self {
            _menu: menu,
            rx,
            commands,
            append_video,
            save_project,
            save_project_as,
            export_video,
            recent_files_submenu,
            recent_projects_submenu,
            undo,
            redo,
            mark_in,
            mark_out,
            clear_selection,
            split_at_playhead,
            delete_selection,
            trim_to_selection,
            reset_timeline,
            layout_dual,
            layout_source,
            layout_output,
            layout_split,
            zoom_fit,
            zoom_50,
            zoom_100,
            zoom_200,
            show_inspector,
            mode_direct,
            mode_smart,
            mode_full,
            save_snapshot,
            save_script,
            scan_packet_index,
            cached_recent_files: Vec::new(),
            cached_recent_projects: Vec::new(),
            last_state: None,
        })
    }

    pub fn drain_commands(&mut self) -> Vec<MenuCommand> {
        let mut cmds = Vec::new();
        while let Ok(event) = self.rx.try_recv() {
            if let Some(cmd) = self.commands.get(&event.id) {
                cmds.push(cmd.clone());
            } else if let Some(rest) = event.id.0.strip_prefix("recent_file:") {
                if let Ok(idx) = rest.parse::<usize>() {
                    if let Some(path) = self.cached_recent_files.get(idx).cloned() {
                        cmds.push(MenuCommand::OpenRecentFile(path));
                    }
                }
            } else if let Some(rest) = event.id.0.strip_prefix("recent_project:") {
                if let Ok(idx) = rest.parse::<usize>() {
                    if let Some(path) = self.cached_recent_projects.get(idx).cloned() {
                        cmds.push(MenuCommand::OpenRecentProject(path));
                    }
                }
            }
        }
        cmds
    }

    pub fn sync(&mut self, s: &NativeMenuState<'_>) {
        // Keep CheckMenuItem checked state strictly in sync on every frame,
        // undoing AppKit/muda's automatic toggle on click.
        let sync_check = |item: &CheckMenuItem, checked: bool| {
            if item.is_checked() != checked {
                item.set_checked(checked);
            }
        };
        sync_check(
            &self.layout_dual,
            s.preview_layout == PreviewLayoutMode::DualSideBySide,
        );
        sync_check(
            &self.layout_source,
            s.preview_layout == PreviewLayoutMode::SourceOnly,
        );
        sync_check(
            &self.layout_output,
            s.preview_layout == PreviewLayoutMode::OutputOnly,
        );
        sync_check(
            &self.layout_split,
            s.preview_layout == PreviewLayoutMode::SplitWipe,
        );

        sync_check(&self.zoom_fit, matches!(s.preview_zoom, PreviewZoom::FitToPanel));
        sync_check(
            &self.zoom_50,
            matches!(s.preview_zoom, PreviewZoom::Scale(v) if (v - 0.5).abs() < 0.01),
        );
        sync_check(
            &self.zoom_100,
            matches!(s.preview_zoom, PreviewZoom::Scale(v) if (v - 1.0).abs() < 0.01),
        );
        sync_check(
            &self.zoom_200,
            matches!(s.preview_zoom, PreviewZoom::Scale(v) if (v - 2.0).abs() < 0.01),
        );
        sync_check(&self.show_inspector, s.show_inspector);

        sync_check(
            &self.mode_direct,
            s.processing_mode == VideoProcessingMode::DirectStreamCopy,
        );
        sync_check(
            &self.mode_smart,
            s.processing_mode == VideoProcessingMode::SmartCopy,
        );
        sync_check(
            &self.mode_full,
            s.processing_mode == VideoProcessingMode::FullProcessing,
        );

        if self.cached_recent_files.as_slice() != s.recent_files {
            self.cached_recent_files = s.recent_files.to_vec();
            populate_recent_submenu(
                &self.recent_files_submenu,
                &self.cached_recent_files,
                "recent_file",
                "No recent files",
            );
        }
        if self.cached_recent_projects.as_slice() != s.recent_projects {
            self.cached_recent_projects = s.recent_projects.to_vec();
            populate_recent_submenu(
                &self.recent_projects_submenu,
                &self.cached_recent_projects,
                "recent_project",
                "No recent projects",
            );
        }

        // Disable Undo/Redo while a text widget has focus so Cmd+Z / Cmd+Shift+Z
        // reaches egui text fields instead of triggering timeline undo/redo.
        let undo_enabled = s.can_undo && !s.keyboard_focus;
        let redo_enabled = s.can_redo && !s.keyboard_focus;

        let next = CachedSyncState {
            is_loaded: s.is_loaded,
            can_export: s.can_export,
            has_selection: s.has_selection,
            delete_label: s.delete_label.clone(),
            undo_enabled,
            redo_enabled,
            undo_label: s.undo_label.clone(),
            redo_label: s.redo_label.clone(),
            can_scan: s.can_scan,
        };

        let prev = self.last_state.as_ref();
        if prev.is_none_or(|p| p.is_loaded != next.is_loaded) {
            self.append_video.set_enabled(next.is_loaded);
            self.save_project.set_enabled(next.is_loaded);
            self.save_project_as.set_enabled(next.is_loaded);
            self.mark_in.set_enabled(next.is_loaded);
            self.mark_out.set_enabled(next.is_loaded);
            self.split_at_playhead.set_enabled(next.is_loaded);
            self.delete_selection.set_enabled(next.is_loaded);
            self.reset_timeline.set_enabled(next.is_loaded);
            self.save_snapshot.set_enabled(next.is_loaded);
            self.save_script.set_enabled(next.is_loaded);
        }
        if prev.is_none_or(|p| p.can_export != next.can_export) {
            self.export_video.set_enabled(next.can_export);
        }
        if prev.is_none_or(|p| p.has_selection != next.has_selection) {
            self.clear_selection.set_enabled(next.has_selection);
            self.trim_to_selection.set_enabled(next.has_selection);
        }
        if prev.is_none_or(|p| p.delete_label != next.delete_label) {
            self.delete_selection.set_text(&next.delete_label);
        }
        if prev.is_none_or(|p| p.undo_enabled != next.undo_enabled) {
            self.undo.set_enabled(next.undo_enabled);
        }
        if prev.is_none_or(|p| p.redo_enabled != next.redo_enabled) {
            self.redo.set_enabled(next.redo_enabled);
        }
        if prev.is_none_or(|p| p.undo_label != next.undo_label) {
            self.undo.set_text(&next.undo_label);
        }
        if prev.is_none_or(|p| p.redo_label != next.redo_label) {
            self.redo.set_text(&next.redo_label);
        }
        if prev.is_none_or(|p| p.can_scan != next.can_scan) {
            self.scan_packet_index.set_enabled(next.can_scan);
        }

        self.last_state = Some(next);
    }
}
