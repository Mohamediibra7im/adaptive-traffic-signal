import type { Metadata, Viewport } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import { Nav } from "@/components/nav";
import { Providers } from "@/components/providers";
import { SITE } from "@/lib/brand";
import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  metadataBase: new URL(SITE.url),
  title: { default: SITE.title, template: `%s | ${SITE.name}` },
  description: SITE.description,
  applicationName: SITE.name,
  keywords: [
    "reinforcement learning", "multi-agent reinforcement learning", "traffic signal control", "adaptive traffic lights",
    "MAPPO", "DQN", "IDQN", "SUMO", "explainable AI", "SHAP", "counterfactual explanations",
  ],
  category: "education",
  alternates: { canonical: "/" },
  openGraph: { type: "website", siteName: SITE.name, title: SITE.title, description: SITE.description, url: "/", locale: "en_US" },
  twitter: { card: "summary_large_image", title: SITE.title, description: SITE.description },
  robots: { index: true, follow: true },
  formatDetection: { telephone: false, email: false, address: false },
};

export const viewport: Viewport = {
  themeColor: [
    { media: "(prefers-color-scheme: light)", color: "#fafaf9" },
    { media: "(prefers-color-scheme: dark)", color: "#09090b" },
  ],
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" suppressHydrationWarning className={`${geistSans.variable} ${geistMono.variable} antialiased`}>
      <body className="flex min-h-[100dvh] flex-col">
        <script
          type="application/ld+json"
          // structured data for search engines: the site and the research project it presents
          dangerouslySetInnerHTML={{
            __html: JSON.stringify({
              "@context": "https://schema.org",
              "@graph": [
                { "@type": "WebSite", name: SITE.name, url: SITE.url, description: SITE.description, inLanguage: "en" },
                {
                  "@type": "SoftwareApplication",
                  name: SITE.title,
                  applicationCategory: "EducationalApplication",
                  operatingSystem: "Web",
                  url: SITE.url,
                  description: SITE.description,
                  offers: { "@type": "Offer", price: "0", priceCurrency: "USD" },
                },
              ],
            }).replace(/</g, "\\u003c"),
          }}
        />
        <Providers>
          <Nav />
          <main className="flex-1">{children}</main>
          <footer className="border-t border-border">
            <div className="mx-auto flex max-w-[1600px] flex-col gap-2 px-4 py-8 text-sm text-muted sm:flex-row sm:items-center sm:justify-between sm:px-6">
              <span>Intelligent Adaptive Traffic Signal Control. Reinforcement Learning course project.</span>
              <span>SUMO + PyTorch + SHAP + Next.js</span>
            </div>
          </footer>
        </Providers>
      </body>
    </html>
  );
}
