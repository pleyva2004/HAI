'use client';

import { saveAs } from 'file-saver';
import { jsPDF } from 'jspdf';
import type { ChoiceKey, SATQuestion } from '@/lib/api/types';

const CHOICE_KEYS: ChoiceKey[] = ['A', 'B', 'C', 'D'];

// jsPDF's built-in Helvetica cannot draw these.
const PDF_REPLACEMENTS: Record<string, string> = {
  '²': '^2',
  '³': '^3',
  '√': 'sqrt',
  'π': 'pi',
  '≤': '<=',
  '≥': '>=',
  '≠': '!=',
  '≈': '~=',
  '×': 'x',
  '÷': '/',
  '−': '-',
  '°': ' deg',
};

const PDF_PATTERN = new RegExp(`[${Object.keys(PDF_REPLACEMENTS).join('')}]`, 'g');

const toPdfText = (text: string) => text.replace(PDF_PATTERN, (c) => PDF_REPLACEMENTS[c]);

const MARGIN = 54;
const LINE_HEIGHT = 15;

function exportToPDF(questions: SATQuestion[]) {
  const doc = new jsPDF({ unit: 'pt', format: 'letter' });
  const width = doc.internal.pageSize.getWidth() - MARGIN * 2;
  const bottom = doc.internal.pageSize.getHeight() - MARGIN;
  let y = MARGIN;

  const write = (text: string, { size = 11, bold = false, indent = 0 } = {}) => {
    doc.setFont('helvetica', bold ? 'bold' : 'normal');
    doc.setFontSize(size);
    const lines: string[] = doc.splitTextToSize(toPdfText(text), width - indent);
    for (const line of lines) {
      if (y > bottom) {
        doc.addPage();
        y = MARGIN;
      }
      doc.text(line, MARGIN + indent, y);
      y += Math.max(LINE_HEIGHT, size * 1.3);
    }
  };

  write('SAT Practice Questions', { size: 18, bold: true });
  y += LINE_HEIGHT;

  questions.forEach((q, i) => {
    write(`${i + 1}. ${q.question}`);
    CHOICE_KEYS.forEach((key) => write(`${key}) ${q.choices[key]}`, { indent: 18 }));
    y += LINE_HEIGHT;
  });

  // Keep the heading from being stranded at the foot of a page.
  if (y > bottom - LINE_HEIGHT * 4) {
    doc.addPage();
    y = MARGIN;
  }
  write('Answer Key', { size: 14, bold: true });
  y += LINE_HEIGHT / 2;

  questions.forEach((q, i) => {
    write(`${i + 1}. ${q.correct_answer}`, { bold: true });
    write(q.explanation, { indent: 18 });
    y += LINE_HEIGHT / 2;
  });

  doc.save('sat-questions.pdf');
}

function exportToJSON(questions: SATQuestion[]) {
  const blob = new Blob([JSON.stringify(questions, null, 2)], {
    type: 'application/json;charset=utf-8',
  });
  saveAs(blob, 'sat-questions.json');
}

export function useExport() {
  return { exportToPDF, exportToJSON };
}
