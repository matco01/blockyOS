import { useCallback, useEffect, useMemo, useState } from "react";
import { BookOpen, Boxes, Code2, Compass, Cpu, FolderKanban, FolderPlus, FlaskConical, MessageSquare, MessageSquarePlus, MonitorCog, Moon, PanelLeft, Plus, Search, Server, Settings as SettingsIcon, SlidersHorizontal, Sun, Trash2 } from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { api, Conversation, MessageStats, Project, Sampling, SearchHit, Status } from "./api";
import AgentPage from "./AgentPage";
import ArenaPage from "./ArenaPage";
import BenchPage from "./BenchPage";
import BlockMark from "./BlockMark";
import Chat from "./Chat";
import CommandMenu, { Command } from "./CommandMenu";
import Dashboard from "./Dashboard";
import Inspector from "./Inspector";
import TestsPage from "./TestsPage";
import ExperimentsPage from "./ExperimentsPage";
import NotebooksPage from "./NotebooksPage";
import InternalsPage from "./InternalsPage";
import ChipStudio from "./ChipStudio";
import ResearchPage from "./ResearchPage";
import ProjectsPage from "./ProjectsPage";
import GuidePage from "./GuidePage";
import { Mode, ModeContext } from "./ui";
import ModelsPage from "./ModelsPage";
import MemoryPage from "./MemoryPage";
import SystemPage from "./SystemPage";
import SettingsPage from "./SettingsPage";
import { GpuPauseBanner } from "./GpuSafety";
import Logo from "./Logo";
import { Page, pageInfo, parseRoute, routeHash, SectionId, sectionOf, SECTIONS } from "./nav";
import { Accent, Theme, useSetting } from "./settings";

export type { Page } from "./nav";

const ICONS: Record<SectionId, LucideIcon> = {
  projects: FolderKanban, chat: MessageSquare, models: Boxes, evaluate: FlaskConical, develop: Code2, chips: Cpu,
  device: Server, settings: SettingsIcon, guide: Compass,
};
const MAC = /mac|iphone|ipad/i.test(navigator.platform);

/** What the device is doing right now, for the top bar. */
function statusText(s: Status | null): string {
  if (!s) return "Not connected";
  if (s.gpu_waiting) return `Cooling GPU · ${s.gpu_waiting.temp_c} → ${s.gpu_waiting.target_c} °C`;
  const busy: Record<string, string> = { benchmark: "Benchmarking…", switching: "Switching model…", arena: "Arena match…", eval: "Running tests…", experiment: "Profiling…", weights: "Building weights…" };
  if (s.busy) return busy[s.busy] ?? "Lab busy…";
  return s.model_ready ? s.model ?? "Model ready" : "Starting model…";
}

/** Renders a search snippet, highlighting the [matched] words. */
function Snippet({ text }: { text: string }) {
  return (
    <>
      {text.split(/(\[[^\]]*\])/).map((part, i) =>
        part.startsWith("[") ? <mark key={i}>{part.slice(1, -1)}</mark> : part,
      )}
    </>
  );
}

export default function App() {
  const initial = parseRoute(window.location.hash);
  const [page, setPage] = useState<Page>(initial.page);
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<number | null>(initial.chat);
  const [projectId, setProjectId] = useState<number | null>(initial.project);
  const [status, setStatus] = useState<Status | null>(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [chatKey, setChatKey] = useState(0); // bumps only when the user switches chats
  const [projects, setProjects] = useState<Project[]>([]);
  const [newProject, setNewProject] = useState(0); // bumps to open the "new project" form
  const [menuOpen, setMenuOpen] = useState(false);
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<SearchHit[] | null>(null);
  const [theme, setTheme] = useSetting<Theme>("theme", "system");

  const [accent, setAccent] = useSetting<Accent>("accent", "violet");
  const [sampling, setSampling] = useSetting<Sampling>("sampling", {});
  const [systemPrompt, setSystemPrompt] = useSetting("systemPrompt", "");
  const [inspectorOpen, setInspectorOpen] = useSetting("inspector", window.location.hash.includes("inspector=1"));
  const [lastStats, setLastStats] = useState<MessageStats | null>(null);
  const [mode, setMode] = useSetting<Mode>("mode", "simple");
  const [thinkBudget, setThinkBudget] = useSetting("thinkBudget", 4096);
  const [confidence, setConfidence] = useSetting("confidence", false);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "system") delete root.dataset.theme;
    else root.dataset.theme = theme;
    if (accent === "violet") delete root.dataset.accent;
    else root.dataset.accent = accent;
  }, [theme, accent]);

  const refresh = useCallback(() => {
    api.conversations().then(setConversations).catch(() => {});
  }, []);

  useEffect(() => { refresh(); }, [refresh]);

  const refreshProjects = useCallback(() => { api.projects().then((d) => setProjects(d.projects)).catch(() => {}); }, []);
  useEffect(() => { refreshProjects(); }, [refreshProjects, page, projectId]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "k") { e.preventDefault(); setMenuOpen((o) => !o); }
      else if (e.key === "Escape") setSidebarOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  // Poll status: fast while the Lab is busy or the model is loading, slow otherwise.
  const fastPoll = !!status?.busy || !status?.model_ready;
  useEffect(() => {
    const poll = () => api.status().then(setStatus).catch(() => setStatus(null));
    poll();
    const t = setInterval(poll, fastPoll ? 1500 : 5000);
    return () => clearInterval(t);
  }, [fastPoll]);

  // Search as you type (debounced).
  useEffect(() => {
    const q = query.trim();
    if (q.length < 3) { setHits(null); return; }
    const t = setTimeout(() => api.search(q).then(setHits).catch(() => setHits([])), 250);
    return () => clearTimeout(t);
  }, [query]);

  // Keep the URL in sync, and follow it when the user presses back/forward.
  useEffect(() => {
    const want = routeHash({ page, chat: activeId, project: projectId });
    const current = window.location.hash.split("?")[0];
    if (current !== want) {
      // Pages with their own query (#/bench?compare=…, #/arena?match=…) manage it themselves.
      window.history.pushState(null, "", want);
    }
  }, [page, activeId, projectId]);

  useEffect(() => {
    const onPop = () => {
      const h = parseRoute(window.location.hash);
      setPage(h.page);
      setProjectId(h.project);
      setActiveId((cur) => {
        if (h.page === "chat" && h.chat !== cur) setChatKey((k) => k + 1);
        return h.chat;
      });
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  const go = (p: Page) => { setPage(p); setSidebarOpen(false); if (p === "projects") setProjectId(null); };
  const openProject = (id: number | null) => { setProjectId(id); setPage("projects"); setSidebarOpen(false); };

  const open = (id: number | null) => {
    setActiveId(id);
    setChatKey((k) => k + 1);
    go("chat");
  };

  const remove = async (id: number) => {
    await api.remove(id);
    if (id === activeId) open(null);
    refresh();
  };

  const section = sectionOf(page);
  const project = projects.find((p) => p.id === projectId);
  const chatTitle = page === "chat" ? conversations.find((c) => c.id === activeId)?.title : undefined;
  const crumb = page === "projects" && projectId != null ? project?.name ?? "Project" : undefined;
  useEffect(() => { document.title = `${chatTitle ?? crumb ?? pageInfo(page).label} · Blocky`; }, [chatTitle, crumb, page]);

  // A section opens on its first page.
  const goSection = (id: SectionId) => { go(SECTIONS.find((s) => s.id === id)!.pages[0].id); };
  const startProject = () => { setNewProject((n) => n + 1); go("projects"); };
  const dark = theme === "dark" || (theme === "system" && window.matchMedia("(prefers-color-scheme: dark)").matches);

  const commands = useMemo<Command[]>(() => (!menuOpen ? [] : [
    ...SECTIONS.flatMap((s) => s.pages.map((p) => ({ id: `page:${p.id}`, group: "Go to", label: p.label, hint: p.what, also: `${p.also ?? ""} ${s.label}`, icon: p.id === "notebooks" ? BookOpen : ICONS[s.id],
      run: () => go(p.id) }))),
    { id: "do:chat", group: "Actions", label: "New chat", icon: MessageSquarePlus, run: () => open(null) },
    { id: "do:project", group: "Actions", label: "New project", icon: FolderPlus, run: startProject },
    { id: "do:theme", group: "Actions", label: dark ? "Use the light theme" : "Use the dark theme", also: "appearance dark light", icon: dark ? Sun : Moon, run: () => setTheme(dark ? "light" : "dark") },
    { id: "do:mode", group: "Actions", label: mode === "simple" ? "Switch to Researcher detail" : "Switch to Guided detail", also: "mode workspace guided researcher pro simple", icon: MonitorCog, run: () => setMode(mode === "simple" ? "pro" : "simple") },
    ...projects.map((p) => ({ id: `project:${p.id}`, group: "Projects", label: p.name, hint: p.goal, icon: FolderKanban, run: () => openProject(p.id) })),
    ...conversations.map((c) => ({ id: `chat:${c.id}`, group: "Chats", label: c.title, icon: MessageSquare, run: () => open(c.id) })),
  ]), [menuOpen, projects, conversations, mode, dark]); // eslint-disable-line react-hooks/exhaustive-deps

  const sideItem = (id: SectionId) => {
    const s = SECTIONS.find((x) => x.id === id)!;
    const Icon = ICONS[id];
    return (
      <button key={id} className={`side-btn ${section.id === id ? "active" : ""}`} aria-current={section.id === id ? "page" : undefined} onClick={() => goSection(id)}>
        <Icon aria-hidden /> {s.label}
      </button>
    );
  };

  return (
    <ModeContext.Provider value={mode}>
      <div className={`app mode-${mode}`}>
        <aside className={`sidebar ${sidebarOpen ? "open" : ""}`}>
          <div className="brand"><Logo size={20} /><span className="brand-name">Blocky</span></div>
          <button className="side-search" onClick={() => { setSidebarOpen(false); setMenuOpen(true); }}>
            <Search aria-hidden /><span>Go to…</span><kbd>{MAC ? "⌘K" : "Ctrl K"}</kbd>
          </button>

          <nav className="side-nav" aria-label="Sections">{SECTIONS.filter((s) => s.place === "main").map((s) => sideItem(s.id))}</nav>

          {section.id === "chat" ? (
            <div className="side-list">
              <div className="side-label">Chats<button className="icon-btn" title="New chat" aria-label="New chat" onClick={() => open(null)}><Plus /></button></div>
              {conversations.length > 0 && <div className="search">
                <Search aria-hidden />
                <input type="search" aria-label="Search inside chats" placeholder="Search inside chats" value={query} onChange={(e) => setQuery(e.target.value)} />
              </div>}
              <div className="history">
                {hits !== null ? (hits.length === 0 ? <div className="empty-hint">No matches</div> : hits.map((h) => (
                  <button key={h.conversation_id} className="history-item hit" onClick={() => { setQuery(""); open(h.conversation_id); }}>
                    <span className="title">{h.title}</span><span className="snippet"><Snippet text={h.snippet} /></span>
                  </button>
                ))) : conversations.length === 0 ? <div className="empty-hint">Your chats will appear here.</div> : conversations.map((c) => (
                  <div key={c.id} className={`history-item ${c.id === activeId && page === "chat" ? "active" : ""}`}>
                    <button className="title" title={c.title} onClick={() => open(c.id)}>{c.title}</button>
                    <button className="delete" title="Delete chat" aria-label={`Delete ${c.title}`} onClick={() => { if (confirm("Delete this conversation?")) remove(c.id); }}><Trash2 /></button>
                  </div>
                ))}
              </div>
            </div>
          ) : (
            <div className="side-list">
              <div className="side-label">Recent projects<button className="icon-btn" title="New project" aria-label="New project" onClick={startProject}><Plus /></button></div>
              <div className="history">
                {projects.length === 0 && <div className="empty-hint">Your projects will appear here.</div>}
                {projects.slice(0, 6).map((p) => (
                  <div key={p.id} className={`history-item ${page === "projects" && p.id === projectId ? "active" : ""}`}>
                    <button className="title" title={p.name} onClick={() => openProject(p.id)}><BlockMark id={p.id} size={18} />{p.name}</button>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="side-foot">
            <nav className="side-nav" aria-label="Device and help">{SECTIONS.filter((s) => s.place === "foot").map((s) => sideItem(s.id))}</nav>
            <div className="mode-switch" title="Guided shows the steps and common settings. Researcher shows every setting, raw data and exports.">
              <span className="mode-label" id="mode-label">Detail</span>
              <div className="segmented" role="group" aria-labelledby="mode-label">
                <button className={mode === "simple" ? "on" : ""} aria-pressed={mode === "simple"} onClick={() => setMode("simple")}>Guided</button>
                <button className={mode === "pro" ? "on" : ""} aria-pressed={mode === "pro"} onClick={() => setMode("pro")}>Researcher</button>
              </div>
            </div>
          </div>
        </aside>
        {sidebarOpen && <div className="scrim" onClick={() => setSidebarOpen(false)} />}

        <main className="main">
          <header className="topbar">
            <button className="icon-btn menu" onClick={() => setSidebarOpen(true)} aria-label="Open navigation"><PanelLeft /></button>
            {crumb != null ? (
              <nav className="crumbs" aria-label="Breadcrumb">
                <button onClick={() => go("projects")}>Projects</button><span aria-hidden>/</span><b aria-current="page">{crumb}</b>
              </nav>
            ) : section.pages.length > 1 ? (
              <>
                {section.pages[0].label !== section.label && <b className="top-section">{section.label}</b>}
                <nav className="subnav" aria-label={`${section.label} pages`}>
                  {section.pages.map((p) => <button key={p.id} className={page === p.id ? "on" : ""} aria-current={page === p.id ? "page" : undefined}
                    onClick={() => go(p.id)}>{p.label}</button>)}
                </nav>
              </>
            ) : <b className="top-section">{section.label}</b>}
            <button className={`status-pill ${status?.model_ready && !status.busy && !status.gpu_waiting ? "ready" : ""}`} onClick={() => go("models")}
              title={status?.context_size ? `Loaded model · ${status.context_size.toLocaleString()} token context. Click to manage models.` : "Manage models"}>
              <span className="dot" /><span className="status-text">{statusText(status)}</span>
            </button>
            {page === "chat" && (
              <button className={`icon-btn ${inspectorOpen ? "on" : ""}`} aria-pressed={inspectorOpen} aria-label="Chat settings and timings" title="Chat settings and timings" onClick={() => setInspectorOpen(!inspectorOpen)}>
                <SlidersHorizontal />
              </button>
            )}
          </header>
          <GpuPauseBanner status={status} onResumed={() => api.status().then(setStatus).catch(() => {})} />

          {page === "chat" && (
            <div className="chat-split">
              <Chat
                key={chatKey}
                initialId={activeId}
                onCreated={(id) => { setActiveId(id); refresh(); }}
                onUpdated={refresh}
                onOpenMemory={() => go("memory")}
                sampling={sampling}
                systemPrompt={systemPrompt}
                thinkBudget={thinkBudget}
                confidence={confidence}
                contextSize={status?.context_size ?? null}
                onStats={setLastStats}
              />
              {inspectorOpen && (
                <Inspector sampling={sampling} setSampling={setSampling} systemPrompt={systemPrompt} setSystemPrompt={setSystemPrompt}
                  thinkBudget={thinkBudget} setThinkBudget={setThinkBudget}
                  confidence={confidence} setConfidence={setConfidence}
                  last={lastStats} ctx={status?.context_size ?? null} onClose={() => setInspectorOpen(false)} />
              )}
            </div>
          )}
          {page === "home" && <Dashboard status={status} go={go} />}
          {page === "experiments" && <ExperimentsPage status={status} />}
          {page === "notebooks" && <NotebooksPage />}
          {page === "agent" && <AgentPage />}
          {page === "internals" && <InternalsPage />}
          {page === "hardware" && <ChipStudio />}
          {page === "projects" && <ProjectsPage projectId={projectId} status={status} open={openProject} startNew={newProject} onChanged={refreshProjects} />}
          {page === "code" && <ResearchPage />}
          {page === "guide" && <GuidePage />}
          {page === "models" && <ModelsPage status={status} />}
          {page === "arena" && <ArenaPage status={status} />}
          {page === "tests" && <TestsPage status={status} />}
          {page === "bench" && <BenchPage status={status} />}
          {page === "memory" && <MemoryPage />}
          {page === "system" && <SystemPage status={status} />}
          {page === "settings" && <SettingsPage status={status} theme={theme} setTheme={setTheme} accent={accent} setAccent={setAccent} />}
        </main>
      </div>
      {menuOpen && <CommandMenu commands={commands} onClose={() => setMenuOpen(false)} />}
    </ModeContext.Provider>
  );
}
