"use client";

import { motion, useReducedMotion } from "motion/react";
import { staggerItem } from "@/components/ui";

/* Client islands so the Team page itself can stay a server component. */
export function StaggerGrid({ as = "div", className, children }: { as?: "div" | "ol"; className?: string; children: React.ReactNode }) {
  const reduce = useReducedMotion();
  const C = as === "ol" ? motion.ol : motion.div;
  return (
    <C className={className} initial={reduce ? false : "hidden"} whileInView="show" viewport={{ once: true, amount: 0.1 }} variants={{ hidden: {}, show: { transition: { staggerChildren: 0.07 } } }}>
      {children}
    </C>
  );
}

export function MotionItem({ as = "div", className, children }: { as?: "div" | "li"; className?: string; children: React.ReactNode }) {
  const C = as === "li" ? motion.li : motion.div;
  return (
    <C className={className} variants={staggerItem} whileHover={{ y: -3 }} transition={{ type: "spring", stiffness: 400, damping: 28 }}>
      {children}
    </C>
  );
}
