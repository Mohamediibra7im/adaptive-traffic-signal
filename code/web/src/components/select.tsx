"use client";

import { CaretUpDown, Check } from "@phosphor-icons/react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import { useEffect, useId, useRef, useState } from "react";
import { cx } from "@/lib/format";

export interface SelectOption {
  value: string;
  label: string;
  hint?: string;
  color?: string;
}

/** Accessible custom dropdown: animated popover, arrow-key navigation, Enter/Space to pick, Esc to close. */
export function Select({
  value,
  onChange,
  options,
  disabled,
  ariaLabel,
}: {
  value: string;
  onChange: (v: string) => void;
  options: SelectOption[];
  disabled?: boolean;
  ariaLabel?: string;
}) {
  const [open, setOpen] = useState(false);
  const [active, setActive] = useState(0);
  // Only keyboard moves scroll the list; hover-driven scrolling made the highlight jump under the pointer.
  const keyNav = useRef(false);
  const root = useRef<HTMLDivElement>(null);
  const list = useRef<HTMLUListElement>(null);
  const id = useId();
  const reduce = useReducedMotion();
  const current = options.find((o) => o.value === value);

  const selectedIdx = Math.max(0, options.findIndex((o) => o.value === value));
  useEffect(() => {
    if (open) setActive(selectedIdx);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- reset only when the popover opens
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const away = (e: PointerEvent) => !root.current?.contains(e.target as Node) && setOpen(false);
    document.addEventListener("pointerdown", away);
    return () => document.removeEventListener("pointerdown", away);
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const el = list.current?.querySelector<HTMLElement>(`[data-idx="${active}"]`);
    if (keyNav.current) el?.scrollIntoView({ block: "nearest" });
    keyNav.current = false;
  }, [active, open]);

  useEffect(() => {
    // On open, bring the chosen option into view once, centred.
    if (open) requestAnimationFrame(() => list.current?.querySelector<HTMLElement>('[aria-selected="true"]')?.scrollIntoView({ block: "center" }));
  }, [open]);

  const pick = (i: number) => {
    if (i < 0 || i >= options.length) return;
    onChange(options[i].value);
    setOpen(false);
  };

  const onKey = (e: React.KeyboardEvent) => {
    if (disabled) return;
    if (!open && ["ArrowDown", "ArrowUp", "Enter", " "].includes(e.key)) {
      e.preventDefault();
      setOpen(true);
      return;
    }
    if (!open) return;
    keyNav.current = true;
    if (e.key === "Escape") setOpen(false);
    else if (e.key === "ArrowDown") setActive((a) => Math.min(a + 1, options.length - 1));
    else if (e.key === "ArrowUp") setActive((a) => Math.max(a - 1, 0));
    else if (e.key === "Home") setActive(0);
    else if (e.key === "End") setActive(options.length - 1);
    else if (e.key === "Enter" || e.key === " ") pick(active);
    else if (e.key === "Tab") setOpen(false);
    else return;
    e.preventDefault();
  };

  return (
    <div ref={root} className="relative w-full">
      <button
        type="button"
        disabled={disabled}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={`${id}-list`}
        aria-label={ariaLabel}
        onClick={() => setOpen((o) => !o)}
        onKeyDown={onKey}
        className={cx(
          "flex h-10 w-full items-center gap-2 rounded-[10px] border bg-surface px-3 text-left text-sm transition-[border-color,box-shadow]",
          "focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-accent disabled:opacity-50",
          open ? "border-accent shadow-[0_0_0_3px_var(--accent-soft)]" : "border-border hover:border-faint",
        )}
      >
        {current?.color && <span className="h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: current.color }} />}
        <span className="flex-1 truncate">{current?.label ?? "Select"}</span>
        <motion.span animate={{ rotate: open ? 180 : 0 }} transition={{ type: "spring", stiffness: 400, damping: 28 }} className="text-faint">
          <CaretUpDown size={15} weight="bold" />
        </motion.span>
      </button>

      <AnimatePresence>
        {open && (
          <motion.ul
            ref={list}
            id={`${id}-list`}
            role="listbox"
            aria-activedescendant={`${id}-opt-${active}`}
            initial={reduce ? false : { opacity: 0, y: -6, scale: 0.97 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={reduce ? { opacity: 0 } : { opacity: 0, y: -4, scale: 0.98 }}
            transition={{ type: "spring", stiffness: 520, damping: 34, mass: 0.6 }}
            style={{ transformOrigin: "top" }}
            onPointerDown={(e) => e.preventDefault() /* keep focus on the trigger, no text selection */}
            onPointerLeave={() => setActive(selectedIdx)}
            className="scroll-slim absolute left-0 right-0 top-[calc(100%+6px)] z-40 flex max-h-[min(22rem,60vh)] min-w-[240px] select-none flex-col gap-0.5 overflow-y-auto overscroll-contain rounded-xl border border-border bg-surface p-1.5 shadow-[0_18px_50px_-18px_rgba(0,0,0,0.45)]"
          >
            {options.map((o, i) => {
              const selected = o.value === value;
              return (
                <motion.li
                  key={o.value}
                  id={`${id}-opt-${i}`}
                  data-idx={i}
                  role="option"
                  aria-selected={selected}
                  initial={reduce ? false : { opacity: 0, x: -4 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ delay: i * 0.025, duration: 0.18 }}
                  onPointerMove={() => active !== i && setActive(i)}
                  onClick={() => pick(i)}
                  className={cx(
                    "relative flex cursor-pointer items-start gap-2.5 rounded-[8px] px-2.5 py-2 text-sm transition-colors",
                    selected ? "bg-accent-soft text-text" : i === active ? "text-text" : "text-muted",
                  )}
                >
                  {i === active && !selected && (
                    <motion.span layoutId={`${id}-hl`} className="absolute inset-0 rounded-[8px] bg-surface-2" transition={{ type: "spring", stiffness: 600, damping: 40 }} />
                  )}
                  {selected && <span className="absolute inset-y-2 left-0 w-[3px] rounded-full bg-accent" />}
                  {i === active && selected && <span className="absolute inset-0 rounded-[8px] ring-1 ring-inset ring-accent/40" />}
                  {o.color && <span className="relative mt-1.5 h-2.5 w-2.5 shrink-0 rounded-full" style={{ background: o.color }} />}
                  <span className="relative flex min-w-0 flex-1 flex-col">
                    <span className={cx("truncate", selected && "font-medium text-text")}>{o.label}</span>
                    {o.hint && <span className={cx("text-xs leading-snug", selected ? "text-accent-text" : "text-faint")}>{o.hint}</span>}
                  </span>
                  {selected && (
                    <motion.span initial={{ scale: 0 }} animate={{ scale: 1 }} className="relative mt-0.5 text-accent">
                      <Check size={15} weight="bold" />
                    </motion.span>
                  )}
                </motion.li>
              );
            })}
          </motion.ul>
        )}
      </AnimatePresence>
    </div>
  );
}
