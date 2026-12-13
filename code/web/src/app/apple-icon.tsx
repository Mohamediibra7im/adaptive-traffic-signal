import { ImageResponse } from "next/og";
import { SIGNAL_PATH, SITE } from "@/lib/brand";

export const size = { width: 180, height: 180 };
export const contentType = "image/png";

export default function AppleIcon() {
  return new ImageResponse(
    (
      <div style={{ display: "flex", width: "100%", height: "100%", alignItems: "center", justifyContent: "center", background: SITE.accent }}>
        <svg width="112" height="112" viewBox="0 0 256 256">
          <path d={SIGNAL_PATH} fill="#18181b" />
        </svg>
      </div>
    ),
    size,
  );
}
