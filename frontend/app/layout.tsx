import type { Metadata } from "next";
import { Plus_Jakarta_Sans, JetBrains_Mono } from "next/font/google";
import "./globals.css";

const jakarta = Plus_Jakarta_Sans({
  subsets: ["latin"],
  variable: "--font-sans",
  weight: ["400", "500", "600", "700"],
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-mono",
  weight: ["400", "500", "600"],
});

export const metadata: Metadata = {
  title: "LangGraph Hybrid RAG & Evaluation Engine",
  description:
    "Stateful LangGraph Hybrid RAG (BM25 + Dense Vector + RRF) with self-correcting relevance grading and automated RAG evaluation.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className={`${jakarta.variable} ${jetbrainsMono.variable}`}>
      <body className="min-h-screen bg-[#E9E6F7] font-sans text-[#1E1B2E] antialiased selection:bg-[#7638FA]/15 selection:text-[#7638FA]">
        {children}
      </body>
    </html>
  );
}