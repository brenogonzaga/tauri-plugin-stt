use tauri::{
    plugin::{Builder, TauriPlugin},
    Manager, Runtime,
};

pub use models::*;

#[cfg(desktop)]
mod desktop;
#[cfg(mobile)]
mod mobile;

mod commands;
mod error;
#[cfg(desktop)]
mod mic_permission;
mod models;
#[cfg(desktop)]
mod paths;

pub use error::{Error, Result};
#[cfg(desktop)]
pub use paths::get_models_dir;

#[cfg(desktop)]
use desktop::Stt;
#[cfg(mobile)]
use mobile::Stt;

/// Extensions to [`tauri::App`], [`tauri::AppHandle`] and [`tauri::Window`] to access the stt APIs.
pub trait SttExt<R: Runtime> {
    fn stt(&self) -> &Stt<R>;
}

impl<R: Runtime, T: Manager<R>> crate::SttExt<R> for T {
    fn stt(&self) -> &Stt<R> {
        self.state::<Stt<R>>().inner()
    }
}

/// Initializes the plugin.
pub fn init<R: Runtime>() -> TauriPlugin<R> {
    Builder::new("stt")
        .invoke_handler(tauri::generate_handler![
            commands::start_listening,
            commands::stop_listening,
            commands::is_available,
            commands::get_supported_languages,
            commands::check_permission,
            commands::request_permission,
            #[cfg(desktop)]
            commands::register_listener,
            #[cfg(desktop)]
            commands::remove_listener,
            commands::list_models,
            commands::install_model,
            commands::remove_model,
            commands::set_active_model,
            commands::unload_model,
        ])
        .setup(|app, api| {
            #[cfg(mobile)]
            let stt = mobile::init(app, api)?;
            #[cfg(desktop)]
            let stt = desktop::init(app, api)?;
            app.manage(stt);
            Ok(())
        })
        .on_event(|_app, _event| {
            #[cfg(desktop)]
            if let tauri::RunEvent::Exit = _event {
                _app.stt().shut_down();
            }
        })
        .build()
}
