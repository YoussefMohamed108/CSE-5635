import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import Link from "next/link";
import { BackendStatus } from "@/components/BackendStatus";
import { ProjectNav } from "@/components/ProjectNav";
import { ProjectSwitcher } from "@/components/ProjectSwitcher";
import "./globals.css";

const geistSans = Geist({ variable: "--font-geist-sans", subsets: ["latin"] });
const geistMono = Geist_Mono({ variable: "--font-geist-mono", subsets: ["latin"] });

export const metadata: Metadata = {
  title: { default: "Computer Vision Portfolio · CSE5635", template: "%s · CV Portfolio" },
  description: "All 18 computer-vision catalog projects from CSE381/CSE5635, with variations, runnable in the browser.",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="en" className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}>
      <body className="flex min-h-full flex-col bg-zinc-950 text-zinc-100">
        <header className="sticky top-0 z-10 flex items-center gap-4 border-b border-zinc-800 bg-zinc-950/90 px-4 py-3 backdrop-blur">
          <Link href="/" className="font-semibold tracking-tight">
            CV Portfolio <span className="text-zinc-500">· CSE5635</span>
          </Link>
          <ProjectSwitcher />
          <div className="ml-auto hidden sm:block">
            <BackendStatus />
          </div>
        </header>
        <div className="flex flex-1">
          <ProjectNav />
          <main className="mx-auto w-full max-w-5xl flex-1 px-4 py-8 sm:px-8">{children}</main>
        </div>
      </body>
    </html>
  );
}
