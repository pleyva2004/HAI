import type { NextConfig } from "next";

const isStaticExport = process.env.STATIC_EXPORT === "true";
const basePath = process.env.NEXT_PUBLIC_BASE_PATH;

const nextConfig: NextConfig = {
  /* config options here */
  ...(isStaticExport && {
    output: "export",
    // GitHub Pages serves directory indexes only with a trailing slash.
    trailingSlash: true,
    // Image optimization needs a server, which Pages does not run.
    images: { unoptimized: true },
    ...(basePath && { basePath }),
  }),
};

export default nextConfig;
