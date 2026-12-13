"use client";

import { ArrowRight, Broadcast, ClockCounterClockwise, List, Moon, Sun, TrafficSignal, X } from "@phosphor-icons/react";
import { AnimatePresence, motion, useReducedMotion } from "motion/react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useTheme } from "next-themes";
import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { flushSync } from "react-dom";
import { cx } from "@/lib/format";
import { useData } from "./providers";

const LINKS = [
  { href: "/", label: "Overview" },
  { href: "/simulator", label: "Simulator" },
  { href: "/results", label: "Results" },
  { href: "/explain", label: "Explainability" },
  { href: "/team", label: "System & Team" },
];

function ThemeToggle() {
  const { resolvedTheme, setTheme } = useTheme();
  const [mounted, setMounted] = useState(false);
  const reduce = useReducedMotion();
  useEffect(() => setMounted(true), []);
  const dark = mounted && resolvedTheme === "dark";

  // Circular reveal from the button using the View Transitions API; plain switch where it is unsupported.
  const toggle = (e: React.MouseEvent<HTMLButtonElement>) => {
    const next = dark ? "light" : "dark";
    if (reduce || !document.startViewTransition) return setTheme(next);
    const r = e.currentTarget.getBoundingClientRect();
    const x = r.left + r.width / 2;
    const y = r.top + r.height / 2;
    const radius = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
    const t = document.startViewTransition(() => flushSync(() => setTheme(next)));
    t.ready.then(() => {
      document.documentElement.animate(
        { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${radius}px at ${x}px ${y}px)`] },
        { duration: 600, easing: "cubic-bezier(0.16, 1, 0.3, 1)", pseudoElement: "::view-transition-new(root)" },
      );
    });
  };

  return (
    <button
      aria-label="Toggle colour theme"
      onClick={toggle}
      className="grid h-9 w-9 cursor-pointer place-items-center overflow-hidden rounded-[10px] border border-border bg-surface text-muted transition-colors hover:text-text active:scale-95"
    >
      <AnimatePresence mode="popLayout" initial={false}>
        {mounted && (
          <motion.span
            key={dark ? "sun" : "moon"}
            className="grid place-items-center"
            initial={reduce ? false : { y: dark ? 18 : -18, rotate: dark ? -90 : 90, opacity: 0 }}
            animate={{ y: 0, rotate: 0, opacity: 1 }}
            exit={reduce ? undefined : { y: dark ? -18 : 18, rotate: dark ? 90 : -90, opacity: 0 }}
            transition={{ type: "spring", stiffness: 320, damping: 22 }}
          >
            {dark ? <Sun size={17} weight="bold" /> : <Moon size={17} weight="bold" />}
          </motion.span>
        )}
      </AnimatePresence>
    </button>
  );
}

function BackendBadge() {
  const { live, meta } = useData();
  if (!meta) return null;
  return (
    <span
      title={live ? "Connected to the Python backend: simulations run live in SUMO" : "Backend offline: showing pre-computed SUMO runs. Start it with python main.py serve"}
      className="hidden h-9 items-center gap-2 rounded-[10px] border border-border bg-surface py-1 pl-1 pr-3 sm:inline-flex"
    >
      <span
        className={cx(
          "relative grid h-7 w-7 place-items-center rounded-[7px]",
          live ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400" : "bg-accent-soft text-accent-text",
        )}
      >
        {live ? <Broadcast size={15} weight="bold" /> : <ClockCounterClockwise size={15} weight="bold" />}
        {live && (
          <span className="absolute -right-0.5 -top-0.5 flex h-2 w-2">
            <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-500 opacity-60 motion-reduce:hidden" />
            <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-500 ring-2 ring-surface" />
          </span>
        )}
      </span>
      <span className="flex flex-col leading-none">
        <span className="text-xs font-medium text-text">{live ? "Live SUMO" : "Replay mode"}</span>
        <span className="mt-0.5 text-[10px] text-faint">{live ? "backend connected" : "pre-computed runs"}</span>
      </span>
    </span>
  );
}

/* Desktop links with one sliding indicator. Its position is measured inside the link row (not the page),
   so scrolling before a navigation cannot throw it off. */
function NavLinks({ isActive }: { isActive: (href: string) => boolean }) {
  const row = useRef<HTMLDivElement>(null);
  const [pill, setPill] = useState<{ x: number; w: number } | null>(null);
  const active = LINKS.find((l) => isActive(l.href))?.href;

  useLayoutEffect(() => {
    const measure = () => {
      const el = row.current?.querySelector<HTMLElement>(`[data-href="${active}"]`);
      setPill(el ? { x: el.offsetLeft, w: el.offsetWidth } : null);
    };
    measure();
    const ro = new ResizeObserver(measure);
    if (row.current) ro.observe(row.current);
    return () => ro.disconnect();
  }, [active]);

  return (
    <div ref={row} className="relative ml-4 hidden items-center gap-1 lg:flex">
      {pill && (
        <motion.span
          aria-hidden
          className="absolute left-0 top-0 h-full rounded-[10px] bg-surface-2"
          initial={false}
          animate={{ x: pill.x, width: pill.w }}
          transition={{ type: "spring", stiffness: 420, damping: 34, mass: 0.8 }}
        >
          <motion.span
            key={active}
            className="absolute inset-x-3 -bottom-[14px] h-[2px] rounded-full bg-accent"
            initial={{ scaleX: 0, opacity: 0 }}
            animate={{ scaleX: 1, opacity: 1 }}
            transition={{ duration: 0.35, delay: 0.12, ease: [0.16, 1, 0.3, 1] }}
          />
        </motion.span>
      )}
      {LINKS.map((l) => (
        <Link
          key={l.href}
          href={l.href}
          data-href={l.href}
          aria-current={isActive(l.href) ? "page" : undefined}
          className={cx(
            "relative rounded-[10px] px-3 py-2 text-sm font-medium transition-colors duration-200",
            isActive(l.href) ? "text-text" : "text-muted hover:text-text",
          )}
        >
          {l.label}
        </Link>
      ))}
    </div>
  );
}

export function Nav() {
  const path = usePathname();
  const isActive = (href: string) => (href === "/" ? path === "/" : path === href || path.startsWith(href + "/"));
  const [open, setOpen] = useState(false);
  const reduce = useReducedMotion();
  useEffect(() => setOpen(false), [path]);
  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && setOpen(false);
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [open]);
  return (
    <header className="sticky top-0 z-30 border-b border-border">
      {/* frosted background on its own layer: backdrop-filter on the header would trap the fixed menu backdrop inside it */}
      <div aria-hidden className="absolute inset-0 -z-10 bg-bg/80 backdrop-blur-md" />
      <nav className="mx-auto flex h-16 max-w-[1600px] items-center gap-4 px-4 sm:px-6">
        <Link href="/" className="flex items-center gap-2 font-semibold tracking-tight">
          <span className="grid h-8 w-8 place-items-center rounded-[10px] bg-accent text-zinc-950">
            <TrafficSignal size={18} weight="fill" />
          </span>
          <span className="hidden sm:inline">SignalMind</span>
        </Link>
        <NavLinks isActive={isActive} />
        <div className="ml-auto flex items-center gap-2">
          <BackendBadge />
          <ThemeToggle />
          <button
            className="grid h-9 w-9 cursor-pointer place-items-center overflow-hidden rounded-[10px] border border-border bg-surface transition-colors active:scale-95 lg:hidden"
            aria-label={open ? "Close menu" : "Open menu"}
            aria-expanded={open}
            onClick={() => setOpen((o) => !o)}
          >
            <AnimatePresence mode="popLayout" initial={false}>
              <motion.span
                key={open ? "x" : "list"}
                className="grid place-items-center"
                initial={reduce ? false : { rotate: open ? -90 : 90, scale: 0.6, opacity: 0 }}
                animate={{ rotate: 0, scale: 1, opacity: 1 }}
                exit={reduce ? undefined : { rotate: open ? 90 : -90, scale: 0.6, opacity: 0 }}
                transition={{ duration: 0.22, ease: [0.16, 1, 0.3, 1] }}
              >
                {open ? <X size={17} weight="bold" /> : <List size={17} weight="bold" />}
              </motion.span>
            </AnimatePresence>
          </button>
        </div>
      </nav>
      <AnimatePresence>
        {open && (
          <>
            {/* dims the page below the header; tap to close */}
            <motion.div
              key="backdrop"
              className="fixed inset-x-0 bottom-0 top-16 -z-20 bg-zinc-950/40 backdrop-blur-[2px] lg:hidden"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              transition={{ duration: 0.25 }}
              onClick={() => setOpen(false)}
            />
            <motion.div
              key="panel"
              initial={{ height: 0 }}
              animate={{ height: "auto" }}
              exit={{ height: 0 }}
              transition={{ duration: reduce ? 0 : 0.38, ease: [0.16, 1, 0.3, 1] }}
              className="overflow-hidden border-t border-border bg-bg/95 lg:hidden"
            >
              <motion.div
                className="flex flex-col gap-1 p-3"
                initial="hidden"
                animate="show"
                exit="hidden"
                variants={{ hidden: { transition: { staggerChildren: 0.03, staggerDirection: -1 } }, show: { transition: { staggerChildren: 0.05, delayChildren: 0.06 } } }}
              >
                {LINKS.map((l) => {
                  const on = isActive(l.href);
                  return (
                    <motion.div
                      key={l.href}
                      variants={{
                        hidden: reduce ? { opacity: 0 } : { opacity: 0, x: -12, filter: "blur(4px)" },
                        show: { opacity: 1, x: 0, filter: "blur(0px)", transition: { duration: 0.35, ease: [0.16, 1, 0.3, 1] } },
                      }}
                    >
                      <Link
                        href={l.href}
                        aria-current={on ? "page" : undefined}
                        className={cx(
                          "group relative flex items-center justify-between rounded-[10px] px-3 py-3 text-sm font-medium transition-colors active:scale-[0.99]",
                          on ? "bg-surface-2 text-text" : "text-muted hover:bg-surface-2/60 hover:text-text",
                        )}
                      >
                        {on && <span className="absolute inset-y-2.5 left-0 w-[3px] rounded-full bg-accent" />}
                        {l.label}
                        <ArrowRight
                          size={14}
                          weight="bold"
                          className={cx("transition-transform group-hover:translate-x-0.5", on ? "text-accent" : "text-faint")}
                        />
                      </Link>
                    </motion.div>
                  );
                })}
              </motion.div>
            </motion.div>
          </>
        )}
      </AnimatePresence>
    </header>
  );
}
