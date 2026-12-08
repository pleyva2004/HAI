import Link from 'next/link';
import { ChartLine, CopyX, Database, Download, Gauge, Lock, PenLine, ShieldCheck, Sigma } from 'lucide-react';
import { Header } from '@/components/layout/Header';
import { Button } from '@/components/ui/button';
import { Card, CardContent } from '@/components/ui/card';
import { PIPELINE_STAGES } from '@/lib/api/types';

const FEATURES = [
  {
    icon: Database,
    title: 'Hybrid question generation',
    detail: 'Real questions from a question bank, combined with AI variations.',
  },
  {
    icon: PenLine,
    title: 'Style matching',
    detail: 'New questions follow the style of your uploaded examples.',
  },
  {
    icon: Gauge,
    title: 'Calibrated difficulty',
    detail: 'Difficulty set on a 0-100 scale instead of vague labels.',
  },
  {
    icon: Sigma,
    title: 'Symbolic verification',
    detail:
      'Every solution step is checked with SymPy before a question is delivered. Wrong drafts are caught and regenerated.',
  },
  {
    icon: ShieldCheck,
    title: 'Multi-model validation',
    detail: 'Answers cross-checked by GPT-4 and Claude.',
  },
  {
    icon: CopyX,
    title: 'Anti-duplication',
    detail: 'Semantic and structural checks catch near-duplicates.',
  },
  {
    icon: Download,
    title: 'Export',
    detail: 'Take any question set to PDF or JSON.',
  },
  {
    icon: ChartLine,
    title: 'Tables and graphs',
    detail: 'Data tables and graphs generated with each question, the way the SAT presents them.',
  },
];

export default function LandingPage() {
  return (
    <div className="min-h-screen bg-gray-50">
      <Header />
      <main className="container mx-auto max-w-5xl px-4 py-12 space-y-12">
        <section className="text-center space-y-4">
          <h1 className="text-3xl md:text-4xl font-bold text-gray-900">
            Hilltop Tutoring Center - AI Coach
          </h1>
          <p className="text-lg text-gray-600">
            SAT practice questions for tutors, matched to the style and difficulty each student needs.
          </p>
        </section>

        <div className="flex items-start gap-3 rounded-lg border border-amber-300 bg-amber-50 p-4 text-amber-900">
          <Lock className="w-5 h-5 mt-0.5 shrink-0" />
          <p>The full AI service is private use only. This public demo runs in your browser on sample questions.</p>
        </div>

        <p className="text-center text-gray-700 max-w-3xl mx-auto">
          An AI-powered SAT question generator that helps tutors create practice questions by combining
          real questions from a question bank with AI-generated variations.
        </p>

        <section className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {FEATURES.map(({ icon: Icon, title, detail }) => (
            <Card key={title} className="bg-white">
              <CardContent className="space-y-2">
                <Icon className="w-6 h-6 text-blue-600" />
                <h2 className="font-semibold text-gray-900">{title}</h2>
                <p className="text-sm text-gray-600">{detail}</p>
              </CardContent>
            </Card>
          ))}
        </section>

        <section className="space-y-4">
          <h2 className="text-2xl font-bold text-center text-gray-900">How it works</h2>
          <ol className="flex flex-wrap justify-center gap-3">
            {PIPELINE_STAGES.map((stage, index) => (
              <li
                key={stage.id}
                className="w-full rounded-lg border bg-white p-3 text-center sm:w-[calc(50%-6px)] lg:w-[calc(25%-9px)]"
              >
                <span className="mx-auto mb-2 flex h-7 w-7 items-center justify-center rounded-full bg-blue-600 text-sm font-semibold text-white">
                  {index + 1}
                </span>
                <h3 className="text-sm font-semibold text-gray-900">{stage.label}</h3>
                <p className="mt-1 text-xs text-gray-500">{stage.detail}</p>
              </li>
            ))}
          </ol>
        </section>

        <section className="flex flex-col sm:flex-row justify-center gap-3">
          <Button asChild size="lg" className="bg-blue-600 text-white hover:bg-blue-700">
            <Link href="/demo">Try the live demo</Link>
          </Button>
          <Button asChild size="lg" variant="outline">
            <Link href="/search">Search the question bank</Link>
          </Button>
        </section>
      </main>
    </div>
  );
}
