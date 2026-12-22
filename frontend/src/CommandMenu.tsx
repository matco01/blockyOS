/* Go to anything: pages, projects, chats and a few actions, from the keyboard (Ctrl/⌘ + K). */
import { useEffect, useId, useMemo, useRef, useState } from "react";
import { Search } from "lucide-react";
import type { LucideIcon } from "lucide-react";
import { rank } from "./nav";

export type Command = { id: string; group: string; label: string; hint?: string; also?: string; icon: LucideIcon; run: () => void };

/** Without a query, long lists (projects, chats) show only their most recent entries. */
const IDLE_MAX = 5;

export default function CommandMenu({ commands, onClose }: { commands: Command[]; onClose: () => void }) {
  const [query, setQuery] = useState("");
  const [at, setAt] = useState(0);
  const list = useRef<HTMLDivElement>(null);
  const dialog = useRef<HTMLDialogElement>(null);
  const id = useId();

  const groups = useMemo(() => {
    const found = rank(commands, query);
    const names = [...new Set((query.trim() ? found : commands).map((c) => c.group))];
    return names.map((name) => {
      const items = found.filter((c) => c.group === name);
      return { name, items: query.trim() ? items : items.slice(0, name === "Go to" ? undefined : IDLE_MAX) };
    });
  }, [commands, query]);
  const flat = groups.flatMap((g) => g.items);
  const current = Math.min(at, flat.length - 1);

  // A native modal dialog keeps the focus inside, closes on Escape and gives the focus back.
  useEffect(() => { dialog.current?.showModal(); }, []);
  useEffect(() => { list.current?.querySelector('[aria-selected="true"]')?.scrollIntoView({ block: "nearest" }); }, [current, query]);

  const run = (c: Command | undefined) => { if (c) { onClose(); c.run(); } };
  const onKey = (e: React.KeyboardEvent) => {
    if (e.nativeEvent.isComposing) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      if (flat.length) setAt((current + (e.key === "ArrowDown" ? 1 : flat.length - 1)) % flat.length);
    } else if (e.key === "Enter") { e.preventDefault(); run(flat[current]); }
  };

  let n = -1;
  return (
    <dialog ref={dialog} className="goto" aria-label="Go to" onClose={onClose} onClick={(e) => { if (e.target === dialog.current) onClose(); }}>
      <div className="goto-box">
        <div className="goto-input">
          <Search aria-hidden />
          <input autoFocus role="combobox" aria-expanded="true" aria-controls={id} aria-activedescendant={flat[current] ? `${id}-${current}` : undefined}
            aria-label="Search pages, projects and chats" placeholder="Go to a page, project or chat" value={query}
            onChange={(e) => { setQuery(e.target.value); setAt(0); }} onKeyDown={onKey} />
          <kbd>Esc</kbd>
        </div>
        <div className="goto-list" ref={list} role="listbox" id={id} aria-label="Results">
          {flat.length === 0 && <p className="goto-none">Nothing matches “{query}”.</p>}
          {groups.filter((g) => g.items.length > 0).map((g) => (
            <div key={g.name} role="group" aria-label={g.name}>
              <div className="goto-group" aria-hidden>{g.name}</div>
              {g.items.map((c) => {
                n += 1;
                const i = n;
                return (
                  <div key={c.id} id={`${id}-${i}`} role="option" aria-selected={i === current} className="goto-item"
                    onMouseMove={() => { if (i !== current) setAt(i); }} onClick={() => run(c)}>
                    <c.icon aria-hidden /><span className="goto-label">{c.label}</span>{c.hint && <span className="goto-hint">{c.hint}</span>}
                  </div>
                );
              })}
            </div>
          ))}
        </div>
      </div>
    </dialog>
  );
}
