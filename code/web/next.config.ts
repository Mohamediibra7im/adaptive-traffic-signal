import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // The Open Graph image routes read the exported experiment data at request time; ship it with them.
  outputFileTracingIncludes: {
    "/opengraph-image": ["./public/data/meta.json", "./public/data/results.json"],
    "/*/opengraph-image": ["./public/data/meta.json", "./public/data/results.json"],
    "/team/*/opengraph-image": ["./public/data/meta.json", "./public/data/results.json"],
  },
  cacheComponents: true,
  partialPrefetching: true,
  turbopack: {
    rules: {
      "*.css": {
        loaders: ["@tailwindcss/turbopack"],
        as: "*.css",
      },
    },
  },
};

export default nextConfig;
