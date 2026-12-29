//! Automatic recovery of one friends deployment after a member disconnects.
use super::{Deployment, LoadRequest, Pool, Status};
use crate::proto::Msg;
use anyhow::{ensure, Context, Result};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};
use tendril_engines::ResolvedModel;

/// How automatic recovery paces itself. One entry of `settle` per attempt.
struct Pace {
    /// The full group has to stay connected this long first. Agents kill an
    /// engine that ignores SIGTERM after 5 s, so its memory is free by then.
    settle: &'static [Duration],
    /// Longest wait for every machine to look at its engine and memory again.
    detect: Duration,
}

const PACE: Pace = Pace {
    settle: &[
        Duration::from_secs(6),
        Duration::from_secs(15),
        Duration::from_secs(45),
    ],
    detect: Duration::from_secs(60),
};

/// The host's engine often dies on the broken RPC stream before the control
/// connection times out. A departure this soon after explains the failure.
const CRASH_WINDOW: Duration = Duration::from_secs(60);
/// Serving this long proves the group works again and restores all attempts.
const STABLE: Duration = Duration::from_secs(600);

/// What was loaded and for whom, to check before loading it again.
pub(super) struct Origin {
    pub request: LoadRequest,
    /// Keys are the authenticated QUIC endpoint IDs (or "local"). A
    /// reusable invitation alone cannot establish a returning identity.
    pub members: std::collections::HashMap<String, String>,
    pub files: Vec<(PathBuf, u64, Option<SystemTime>)>,
}

impl Origin {
    pub fn check_model(
        &self,
        old: &ResolvedModel,
        new: &ResolvedModel,
        files: &[(PathBuf, u64, Option<SystemTime>)],
    ) -> Result<()> {
        if serde_json::to_value(old)? != serde_json::to_value(new)? || self.files != files {
            return Err(ModelChanged.into());
        }
        Ok(())
    }
}

/// Recovery brings back the same model, never whatever replaced its file.
#[derive(Debug)]
struct ModelChanged;

impl std::fmt::Display for ModelChanged {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("the model changed since it was loaded")
    }
}

impl std::error::Error for ModelChanged {}

/// Size and modification time of every local file behind a model.
pub(super) fn file_stamps(model: &ResolvedModel) -> Vec<(PathBuf, u64, Option<SystemTime>)> {
    let mut paths: Vec<PathBuf> = Vec::new();
    if let Some(first) = model.local_path.as_deref().map(Path::new) {
        let name = first.file_name().unwrap_or_default().to_string_lossy();
        match tendril_core::model::gguf::part_names(&name) {
            Ok(parts) => paths.extend(parts.map(|p| first.with_file_name(p))),
            Err(_) => paths.push(first.into()),
        };
    }
    paths.extend(model.params["mmproj_path"].as_str().map(PathBuf::from));
    paths
        .into_iter()
        .filter_map(|p| {
            let meta = std::fs::metadata(&p).ok()?;
            Some((p, meta.len(), meta.modified().ok()))
        })
        .collect()
}

/// Whether a failed shared model may come back without the host.
#[derive(Default)]
pub(super) struct Recovery {
    /// Attempts used since the group last served for `STABLE`.
    attempts: usize,
    /// An automatic load that hasn't been ready yet.
    retrying: bool,
    ready: Option<Instant>,
    failed: Option<Instant>,
    /// Someone left while the group was loading or serving the model.
    lost: bool,
    /// The host has to act.
    held: bool,
    announced: bool,
}

impl Recovery {
    pub fn ready(&mut self) {
        self.ready = Some(Instant::now());
        self.retrying = false;
        self.announced = false;
    }

    pub fn failed(&mut self) {
        self.failed = Some(Instant::now());
        if self.ready.is_some_and(|t| t.elapsed() >= STABLE) {
            self.attempts = 0;
        }
    }

    pub fn member_lost(&mut self, server_started: bool) {
        // A missing peer interrupts even the first load. While sending
        // weights, the host engine can notice a broken RPC stream before
        // the control connection times out. Only allow that grace period
        // once the server actually started. A failed worker setup followed
        // by someone leaving must not trigger another download.
        self.lost |= self.failed.is_none_or(|t| {
            (self.ready.is_some() || server_started) && t.elapsed() <= CRASH_WINDOW
        });
    }

    pub fn hold(&mut self) {
        self.held = true;
    }

    /// The state of the deployment an attempt puts in this one's place.
    pub fn successor(&self) -> Self {
        Self {
            attempts: self.attempts,
            retrying: true,
            announced: true,
            ..Default::default()
        }
    }
}

impl Deployment {
    pub(super) fn recoverable(&self) -> bool {
        let st = self.state.lock().unwrap();
        let r = &st.recovery;
        st.status == Status::Failed && !r.held && (r.lost || r.retrying)
    }
}

/// Opt-in recovery. One task per pool runs this, one attempt at a time.
///
/// A failed deployment that stays listed is the only thing that authorizes a
/// reload. Unloading it, loading something else (which needs an unload) and
/// removing a machine all take that away, whatever stage recovery is at.
impl Pool {
    /// Reload the shared model whenever everyone it was loaded for is back.
    pub async fn auto_recover(self: Arc<Self>) -> Result<()> {
        ensure!(
            self.participants.is_some(),
            "automatic recovery needs a friends group"
        );
        self.recover_at(&PACE).await;
        Ok(())
    }

    async fn recover_at(self: &Arc<Self>, pace: &Pace) {
        loop {
            // Created before looking, so no change in between is missed.
            let changed = self.changed.notified();
            match self.next_recovery(pace) {
                Some(dep) => self.recover(&dep, pace).await,
                None => changed.await,
            }
        }
    }

    /// The failed model to bring back now, if its whole group is here.
    fn next_recovery(&self, pace: &Pace) -> Option<Arc<Deployment>> {
        let dep = self.deployments().pop()?;
        let mut people: Vec<_> = dep.origin.members.values().map(String::as_str).collect();
        people.sort_unstable();
        let hold = |why: String| {
            dep.state.lock().unwrap().recovery.hold();
            self.event("warn", why, Some(&dep.name));
        };
        if people.windows(2).any(|w| w[0] == w[1]) && !dep.state.lock().unwrap().recovery.held {
            hold(format!(
                "{} won't recover automatically because two machines share a name. Give each a different --name and load it again",
                dep.name
            ));
        }
        if !dep.recoverable() {
            return None;
        }
        let (attempts, announce) = {
            let r = &mut dep.state.lock().unwrap().recovery;
            (r.attempts, !std::mem::replace(&mut r.announced, true))
        };
        if attempts >= pace.settle.len() {
            hold(format!(
                "Stopped recovering {} after {attempts} attempts. Unload it, then load it again",
                dep.name
            ));
            return None;
        }
        if announce {
            self.event(
                "info",
                format!(
                    "{} will reload once the same group is connected ({}). Unload it to cancel",
                    dep.name,
                    people.join(", ")
                ),
                Some(&dep.name),
            );
        }
        let ms = self.machines.lock().unwrap();
        let matches = ms.len() == people.len()
            && ms
                .values()
                .all(|m| dep.origin.members.get(&m.key) == Some(&m.profile.name));
        matches.then_some(dep)
    }

    async fn recover(self: &Arc<Self>, dep: &Arc<Deployment>, pace: &Pace) {
        let sessions = self.sessions();
        let attempt = dep.state.lock().unwrap().recovery.attempts;
        let Some(&delay) = pace.settle.get(attempt) else {
            return;
        };
        tokio::select! {
            biased;
            _ = self.until(|| !dep.recoverable() || !self.listed(dep) || self.sessions() != sessions) => return,
            _ = tokio::time::sleep(delay) => {}
        }
        let attempt = {
            let r = &mut dep.state.lock().unwrap().recovery;
            r.attempts += 1;
            r.attempts
        };
        let of = pace.settle.len();
        self.event(
            "info",
            format!(
                "Everyone is back. Recovering {} (attempt {attempt}/{of})",
                dep.name
            ),
            Some(&dep.name),
        );
        let load = async {
            self.check_engines(&sessions, pace.detect).await?;
            // Look at the model again too, not at a remembered answer.
            self.resolved.lock().unwrap().clear();
            self.load_replacing(&dep.origin.request, Some((dep, &sessions)))
                .await
        };
        let result = tokio::select! {
            biased;
            r = load => r,
            _ = self.until(|| !dep.recoverable() || !self.listed(dep)) => return,
        };
        // A cancelled recovery isn't an error: the host already knows.
        let Err(e) = result else { return };
        if !self.listed(dep) || !dep.recoverable() {
            return;
        }
        let changed = e.is::<ModelChanged>();
        if changed {
            dep.state.lock().unwrap().recovery.hold();
        }
        self.event(
            "warn",
            format!(
                "Couldn't recover {} (attempt {attempt}/{of}). {e:#}{}",
                dep.name,
                if changed {
                    ". Unload it, then load the one you want"
                } else {
                    ""
                }
            ),
            Some(&dep.name),
        );
    }

    /// Have every machine measure its free memory now, not when it joined.
    async fn check_engines(&self, sessions: &[u64], wait: Duration) -> Result<()> {
        let checks = || -> Vec<u64> {
            let ms = self.machines.lock().unwrap();
            ms.values().map(|m| m.detected).collect()
        };
        let before = checks();
        for m in self.machines.lock().unwrap().values() {
            let _ = m.tx.send(Msg::Detect);
        }
        tokio::time::timeout(
            wait,
            self.until(|| {
                self.sessions() != sessions || checks().iter().zip(&before).all(|(a, b)| a > b)
            }),
        )
        .await
        .context("not every machine finished checking its engine and memory")?;
        ensure!(
            self.sessions() == sessions,
            "someone disconnected while checking the machines"
        );
        Ok(())
    }

    /// Wait for a condition that only changes along with the pool.
    async fn until(&self, done: impl Fn() -> bool) {
        loop {
            let changed = self.changed.notified();
            if done() {
                return;
            }
            changed.await;
        }
    }

    fn listed(&self, dep: &Arc<Deployment>) -> bool {
        self.deployments().iter().any(|d| Arc::ptr_eq(d, dep))
    }

    fn sessions(&self) -> Vec<u64> {
        let ms = self.machines.lock().unwrap();
        ms.values().map(|m| m.session).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{MachineEntry, PoolOptions};
    use super::*;
    use crate::proto::RoleState;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
    use tendril_core::model::gguf::write::{kv_str, kv_u32, string};
    use tendril_core::presets::node_from_spec;
    use tendril_core::Bytes;
    use tendril_engines::engines::llamacpp;
    use tendril_engines::{Detection, Role};
    use tokio::sync::mpsc;

    const FAST: Pace = Pace {
        settle: &[Duration::from_millis(20); 3],
        detect: Duration::from_secs(20),
    };
    const MIB: u64 = 1 << 20;

    /// Three machines whose agents answer at once. Everything between the
    /// messages (planning, reservations, starts, failures) is the real pool.
    struct Lab {
        pool: Arc<Pool>,
        dir: tempfile::TempDir,
        agents: Arc<Agents>,
    }

    #[derive(Default)]
    struct Agents {
        starts: AtomicUsize,
        detects: AtomicUsize,
        broken: AtomicBool,
        silent: AtomicBool,
        loading: AtomicBool,
    }

    fn write_model(path: &Path, layers: u32) {
        let mut b = b"GGUF".to_vec();
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&u64::from(layers).to_le_bytes());
        b.extend_from_slice(&4u64.to_le_bytes());
        kv_str(&mut b, "general.architecture", "llama");
        kv_u32(&mut b, "llama.block_count", layers);
        kv_u32(&mut b, "llama.embedding_length", 2048);
        kv_u32(&mut b, "llama.attention.head_count", 32);
        for i in 0..layers {
            string(&mut b, &format!("blk.{i}.attn_q.weight"));
            b.extend_from_slice(&2u32.to_le_bytes());
            b.extend_from_slice(&2048u64.to_le_bytes());
            b.extend_from_slice(&8192u64.to_le_bytes());
            b.extend_from_slice(&0u32.to_le_bytes()); // F32: 64 MiB each
            b.extend_from_slice(&(u64::from(i) * 64 * MIB).to_le_bytes());
        }
        std::fs::write(path, b).unwrap();
    }

    impl Lab {
        async fn new() -> Self {
            let pool = Pool::start_friends(
                PoolOptions {
                    control_port: 0,
                    token: "test".into(),
                    name: "group".into(),
                    default_context: 512,
                    default_concurrency: 1,
                },
                3,
            )
            .await
            .unwrap();
            let dir = tempfile::tempdir().unwrap();
            write_model(&dir.path().join("m.gguf"), 6);
            let lab = Lab {
                pool,
                dir,
                agents: Default::default(),
            };
            lab.join("local", "host");
            lab.join("k1", "ana");
            lab.join("k2", "bo");
            lab
        }

        fn join(&self, key: &str, name: &str) {
            self.join_with(key, name, 8 << 30);
        }

        fn join_with(&self, key: &str, name: &str, share: u64) {
            let mut profile = node_from_spec(name, "m5:16").unwrap();
            crate::machine::apply_memory_cap(&mut profile, Some(Bytes(share)));
            let (tx, mut rx) = mpsc::unbounded_channel();
            let session = self.pool.sessions.fetch_add(1, SeqCst);
            let old = self.pool.machines.lock().unwrap().insert(
                key.into(),
                MachineEntry {
                    key: key.into(),
                    profile,
                    engines: vec![Detection {
                        engine: llamacpp::ID.into(),
                        ready: true,
                        version: Some("b1".into()),
                        roles: vec!["serve".into(), "split-worker".into()],
                        ..Default::default()
                    }],
                    tx,
                    address: "127.0.0.1".into(),
                    tunnel_port: 1,
                    local: key == "local",
                    rtt_ms: None,
                    session,
                    detected: 0,
                    member: None,
                },
            );
            if old.is_some() {
                self.pool.machine_lost(key, name);
            }
            self.pool.bump();
            let (pool, agents, key) = (self.pool.clone(), self.agents.clone(), key.to_string());
            tokio::spawn(async move {
                while let Some(m) = rx.recv().await {
                    match m {
                        Msg::Detect => {
                            agents.detects.fetch_add(1, SeqCst);
                            if !agents.silent.load(SeqCst) {
                                if let Some(m) = pool.machines.lock().unwrap().get_mut(&key) {
                                    m.detected += 1;
                                }
                                pool.bump();
                            }
                        }
                        Msg::Start {
                            deployment, role, ..
                        } => {
                            agents.starts.fetch_add(1, SeqCst);
                            let id = serde_json::from_str::<Role>(&role).unwrap().id;
                            let say = |state| pool.role_update(&key, &deployment, &id, state);
                            if agents.broken.load(SeqCst) {
                                say(RoleState::Failed {
                                    error: "out of memory".into(),
                                    log: vec![],
                                });
                                continue;
                            }
                            say(RoleState::Started {
                                ports: vec![(String::new(), 9)],
                            });
                            if key == "local" && agents.loading.load(SeqCst) {
                                continue;
                            }
                            say(RoleState::Ready);
                        }
                        _ => {}
                    }
                }
            });
        }

        fn leave(&self, key: &str) {
            let gone = self.pool.machines.lock().unwrap().remove(key).unwrap();
            self.pool.machine_lost(key, &gone.profile.name);
            self.pool.bump();
        }

        fn request(&self) -> LoadRequest {
            LoadRequest {
                engine: llamacpp::ID.into(),
                model: self.dir.path().join("m.gguf").display().to_string(),
                ..Default::default()
            }
        }

        async fn load(&self) {
            // The dashboard confirms the exact plan it showed.
            let req = LoadRequest {
                expect_version: Some(self.pool.version()),
                ..self.request()
            };
            self.pool.load(&req).await.unwrap();
            self.ready("d1").await;
        }

        fn supervise(&self) {
            let pool = self.pool.clone();
            tokio::spawn(async move { pool.recover_at(&FAST).await });
        }

        fn dep(&self) -> Arc<Deployment> {
            self.pool.deployments().pop().expect("a deployment")
        }

        async fn wait(&self, what: &str, done: impl Fn() -> bool) {
            let r = tokio::time::timeout(Duration::from_secs(20), async {
                while !done() {
                    tokio::time::sleep(Duration::from_millis(2)).await;
                }
            });
            let ok = r.await.is_ok();
            assert!(ok, "never saw {what}: {:#?}", self.texts());
        }

        async fn ready(&self, id: &str) {
            self.wait(id, || {
                self.pool
                    .deployments()
                    .iter()
                    .any(|d| d.id == id && d.status() == Status::Ready)
            })
            .await;
        }

        fn texts(&self) -> Vec<String> {
            self.pool.history().into_iter().map(|e| e.text).collect()
        }

        fn said(&self, text: &str) -> usize {
            self.texts().iter().filter(|t| t.contains(text)).count()
        }

        fn starts(&self) -> usize {
            self.agents.starts.load(SeqCst)
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn host_shortfall_stops_the_group_before_members_start() {
        let lab = Lab::new().await;
        let cache = lab.dir.path().join("custom-cache");
        *lab.pool.host_cache.lock().unwrap() = Some(cache.clone());
        let req = lab.request();
        assert!(lab.pool.plan(&req).await.unwrap().fits);
        // Keep a valid, small layer geometry, then substitute an oversized
        // remote file in the resolution cache without making HTTP requests.
        {
            let mut resolved = lab.pool.resolved.lock().unwrap();
            let (_, model) = resolved.values_mut().next().unwrap();
            model.local_path = None;
            model.files = vec![tendril_engines::RemoteFile {
                name: "org/model.gguf".into(),
                url: "https://example.org/model.gguf".into(),
                size: u64::MAX,
                engine_dir: None,
            }];
        }
        let plan = lab.pool.plan(&req).await.unwrap();
        assert!(!plan.fits);
        assert!(plan.reason.unwrap().contains("insufficient disk space"));
        let err = lab.pool.load(&req).await.unwrap_err().to_string();
        assert!(err.contains("insufficient disk space") && !err.contains("custom-cache"));
        assert!(lab.pool.deployments().is_empty());
        assert_eq!(lab.starts(), 0);
        assert!(!cache.exists());
    }

    #[tokio::test]
    async fn recovery_replaces_the_manual_unload_and_load() {
        // Default: the group is whole again, yet the host must do two things.
        let lab = Lab::new().await;
        lab.load().await;
        lab.leave("k1");
        lab.join("k1", "ana");
        assert_eq!(lab.dep().status(), Status::Failed);
        let refused = lab.pool.load(&lab.request()).await.unwrap_err();
        assert!(refused.to_string().contains("unload the current"));
        lab.pool.unload("m").unwrap();
        lab.pool.load(&lab.request()).await.unwrap();
        lab.ready("d2").await;
        assert_eq!((lab.starts(), lab.agents.detects.load(SeqCst)), (6, 0));

        // Opted in: none, and memory was measured again on all three first.
        let lab = Lab::new().await;
        lab.supervise();
        lab.load().await;
        lab.leave("k1");
        assert_eq!(lab.dep().status(), Status::Failed);
        assert!(lab.dep().api_port().is_none());
        lab.join("k1", "ana");
        lab.ready("d2").await;
        assert_eq!((lab.starts(), lab.agents.detects.load(SeqCst)), (6, 3));
        assert_eq!(lab.pool.deployments().len(), 1);
        let reserved: usize = lab.dep().budgets.len();
        assert_eq!(reserved, 3);
    }

    #[tokio::test]
    async fn only_the_same_full_group_gets_the_model_back() {
        let lab = Lab::new().await;
        lab.load().await;
        lab.leave("k1");
        assert!(lab.dep().recoverable());
        assert!(lab.pool.next_recovery(&FAST).is_none(), "partial group");
        lab.join("k3", "eve");
        assert!(lab.pool.next_recovery(&FAST).is_none(), "a stranger");
        lab.leave("k3");
        lab.join("k3", "ana");
        assert!(lab.pool.next_recovery(&FAST).is_none(), "name only");
        lab.leave("k3");
        lab.join("k1", "eve");
        assert!(lab.pool.next_recovery(&FAST).is_none(), "changed name");
        lab.leave("k1");
        lab.join("k1", "ana");
        assert!(lab.pool.next_recovery(&FAST).is_some());
        // The host sends someone away: coming back needs the host.
        lab.pool.remove_machine("ana").unwrap();
        lab.join("k1", "ana");
        assert!(lab.pool.next_recovery(&FAST).is_none());
        assert_eq!(lab.starts(), 3);

        let twins = Lab::new().await;
        twins.leave("k2");
        twins.join("k2", "ana");
        twins.load().await;
        twins.leave("k2");
        twins.join("k2", "ana");
        assert!(twins.pool.next_recovery(&FAST).is_none());
        assert_eq!(twins.said("share a name"), 1);
    }

    #[tokio::test]
    async fn an_interrupted_first_load_needs_the_same_group_and_fresh_checks() {
        for rpc_failed_first in [false, true] {
            let lab = Lab::new().await;
            lab.supervise();
            lab.agents.loading.store(true, SeqCst);
            lab.pool.load(&lab.request()).await.unwrap();
            lab.wait("server loading", || lab.starts() == 3).await;
            let dep = lab.dep();
            assert_eq!(dep.status(), Status::Loading);
            if rpc_failed_first {
                let host = dep.roles.iter().find(|r| r.serves_api).unwrap();
                lab.pool.role_update(
                    "local",
                    &dep.id,
                    &host.id,
                    RoleState::Failed {
                        error: "lost RPC stream".into(),
                        log: vec![],
                    },
                );
                assert!(!dep.recoverable(), "an engine error alone cannot restart");
            }
            lab.leave("k2");
            assert_eq!(dep.status(), Status::Failed);
            assert!(dep.recoverable());
            lab.join("new-key", "bo");
            assert!(lab.pool.next_recovery(&FAST).is_none());
            lab.leave("new-key");
            lab.agents.loading.store(false, SeqCst);
            lab.join("k2", "bo");
            lab.ready("d2").await;
            assert_eq!((lab.starts(), lab.agents.detects.load(SeqCst)), (6, 3));
        }
    }

    #[tokio::test]
    async fn dropping_before_the_host_starts_is_distinct_from_a_failed_setup() {
        let mut r = Recovery::default();
        r.member_lost(false);
        assert!(r.lost);
        let mut r = Recovery::default();
        r.failed();
        r.member_lost(false);
        assert!(!r.lost);
        r.failed = Instant::now().checked_sub(CRASH_WINDOW * 2);
        r.member_lost(true);
        assert!(!r.lost);
    }

    #[tokio::test]
    async fn unrelated_failures_do_not_trigger_recovery() {
        let crash = |lab: &Lab| {
            let state = RoleState::Exited {
                code: Some(1),
                log: vec![],
            };
            let dep = lab.dep();
            let head = dep.roles.iter().find(|r| r.serves_api).unwrap();
            lab.pool.role_update("local", &dep.id, &head.id, state);
        };
        // The engine died while everyone was here.
        let lab = Lab::new().await;
        lab.load().await;
        crash(&lab);
        assert_eq!(lab.dep().status(), Status::Failed);
        assert!(!lab.dep().recoverable());
        // Someone leaves long after that: unrelated.
        let long_ago = Instant::now().checked_sub(CRASH_WINDOW * 2).unwrap();
        lab.dep().state.lock().unwrap().recovery.failed = Some(long_ago);
        lab.leave("k1");
        assert!(!lab.dep().recoverable());

        // The engine notices the broken stream before the pool does.
        let lab = Lab::new().await;
        lab.load().await;
        crash(&lab);
        lab.leave("k1");
        assert!(lab.dep().recoverable());

        // It never worked in the first place.
        let lab = Lab::new().await;
        lab.agents.broken.store(true, SeqCst);
        lab.pool.load(&lab.request()).await.unwrap();
        lab.wait("the failure", || lab.dep().status() == Status::Failed)
            .await;
        lab.leave("k1");
        assert!(!lab.dep().recoverable());
    }

    #[tokio::test]
    async fn repeated_reconnects_stop_after_three_loads_unless_service_was_stable() {
        let lab = Lab::new().await;
        lab.supervise();
        lab.load().await;
        for n in 2..=4 {
            // Alternate a clean drop with a reconnect that beats the timeout.
            if n % 2 == 0 {
                lab.leave("k1");
            }
            lab.join("k1", "ana");
            lab.ready(&format!("d{n}")).await;
        }
        assert_eq!(lab.starts(), 3 * 4);
        let stable = Instant::now().checked_sub(STABLE).unwrap();
        lab.dep().state.lock().unwrap().recovery.ready = Some(stable);
        lab.join("k1", "ana");
        lab.ready("d5").await;
        for n in 6..=7 {
            lab.join("k1", "ana");
            lab.ready(&format!("d{n}")).await;
        }
        lab.join("k1", "ana");
        lab.wait("the limit", || lab.said("Stopped recovering") == 1)
            .await;
        assert_eq!(lab.starts(), 3 * 7);
        assert_eq!(lab.dep().status(), Status::Failed);
        lab.join("k1", "ana");
        assert!(lab.pool.next_recovery(&FAST).is_none());
    }

    #[tokio::test]
    async fn errors_are_bounded_and_nothing_starts_without_room() {
        // Engines that fail: three attempts, each started on all or fewer.
        let lab = Lab::new().await;
        lab.supervise();
        lab.load().await;
        lab.agents.broken.store(true, SeqCst);
        lab.join("k1", "ana");
        lab.wait("the limit", || lab.said("Stopped recovering") == 1)
            .await;
        assert_eq!(lab.said("Recovering m (attempt"), 3);
        assert!(lab.starts() <= 3 * 4);
        assert_eq!(lab.dep().id, "d4");

        // The friend came back sharing too little.
        let lab = Lab::new().await;
        lab.supervise();
        lab.load().await;
        lab.leave("k1");
        lab.join_with("k1", "ana", 64 * MIB);
        lab.wait("the limit", || lab.said("Stopped recovering") == 1)
            .await;
        assert_eq!(lab.said("ana needs"), 3);
        assert_eq!((lab.starts(), lab.agents.detects.load(SeqCst)), (3, 9));
        assert_eq!(lab.dep().id, "d1");

        // A different file under the same name is never loaded.
        for same_header in [false, true] {
            let lab = Lab::new().await;
            lab.supervise();
            lab.load().await;
            lab.leave("k1");
            let path = lab.dir.path().join("m.gguf");
            if same_header {
                let mut bytes = std::fs::read(&path).unwrap();
                bytes.push(0);
                std::fs::write(&path, bytes).unwrap();
            } else {
                write_model(&path, 7);
            }
            lab.join("k1", "ana");
            lab.wait("the refusal", || lab.said("the model changed") == 1)
                .await;
            assert_eq!(lab.said("Recovering m (attempt"), 1);
            assert_eq!(lab.starts(), 3);
            assert!(!lab.dep().recoverable());
        }
    }

    #[tokio::test]
    async fn an_unload_wins_at_any_stage_and_duplicates_are_impossible() {
        let lab = Lab::new().await;
        lab.supervise();
        lab.supervise();
        lab.load().await;
        lab.join("k1", "ana");
        lab.ready("d2").await;
        // Two supervisors, one replacement.
        assert_eq!(lab.pool.deployments().len(), 1);
        assert_eq!(lab.starts(), 6);

        let lab = Lab::new().await;
        lab.supervise();
        lab.load().await;
        lab.agents.silent.store(true, SeqCst);
        lab.join("k1", "ana");
        lab.wait("the checks", || lab.agents.detects.load(SeqCst) == 3)
            .await;
        // The host unloads and picks another model while recovery is running.
        lab.pool.unload("m").unwrap();
        lab.agents.silent.store(false, SeqCst);
        let other = lab.dir.path().join("other.gguf");
        write_model(&other, 5);
        let req = LoadRequest {
            model: other.display().to_string(),
            ..lab.request()
        };
        assert_eq!(lab.pool.load(&req).await.unwrap(), "other");
        lab.ready("d2").await;
        assert_eq!(lab.starts(), 6);
        assert_eq!(lab.dep().name, "other");
        assert_eq!(lab.said("Couldn't recover"), 0);

        // The last moment: an unload between planning and the swap.
        let lab = Lab::new().await;
        lab.load().await;
        lab.join("k1", "ana");
        let old = lab.dep();
        let checked = lab.pool.sessions();
        lab.join("k1", "ana");
        let e = lab
            .pool
            .load_replacing(&lab.request(), Some((&old, &checked)))
            .await;
        assert!(e.unwrap_err().to_string().contains("reconnected"));
        assert!(Arc::ptr_eq(&lab.dep(), &old));
        // Or the host removed someone, who then joined again.
        lab.pool.remove_machine("ana").unwrap();
        lab.join("k1", "ana");
        let checked = lab.pool.sessions();
        let e = lab
            .pool
            .load_replacing(&lab.request(), Some((&old, &checked)))
            .await;
        assert!(e.unwrap_err().to_string().contains("cancelled"));
        assert!(Arc::ptr_eq(&lab.dep(), &old));
        lab.pool.unload("m").unwrap();
        let e = lab
            .pool
            .load_replacing(&lab.request(), Some((&old, &checked)))
            .await;
        assert!(e.unwrap_err().to_string().contains("cancelled"));
        assert!(lab.pool.deployments().is_empty());
        assert_eq!(lab.starts(), 3);
    }
}
