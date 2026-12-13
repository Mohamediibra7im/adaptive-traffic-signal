"use client";

import { ThemeProvider } from "next-themes";
import { createContext, useContext, useEffect, useState } from "react";
import { backendAvailable, loadMeta, loadResults } from "@/lib/api";
import type { Meta, Results } from "@/lib/types";

interface DataState {
  meta: Meta | null;
  results: Results | null;
  live: boolean;
  error: string | null;
}

const DataCtx = createContext<DataState>({ meta: null, results: null, live: false, error: null });
export const useData = () => useContext(DataCtx);

function DataProvider({ children }: { children: React.ReactNode }) {
  const [s, setS] = useState<DataState>({ meta: null, results: null, live: false, error: null });
  useEffect(() => {
    let alive = true;
    (async () => {
      try {
        const live = await backendAvailable();
        const [meta, results] = await Promise.all([loadMeta(), loadResults()]);
        if (alive) setS({ meta, results, live, error: null });
      } catch (e) {
        if (alive) setS((p) => ({ ...p, error: String(e) }));
      }
    })();
    return () => {
      alive = false;
    };
  }, []);
  return <DataCtx.Provider value={s}>{children}</DataCtx.Provider>;
}

export function Providers({ children }: { children: React.ReactNode }) {
  return (
    <ThemeProvider attribute="class" defaultTheme="system" enableSystem disableTransitionOnChange>
      <DataProvider>{children}</DataProvider>
    </ThemeProvider>
  );
}
