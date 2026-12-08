'use client';

import { saveAs } from 'file-saver';
import { jsPDF } from 'jspdf';
import type { ChoiceKey, SATQuestion } from '@/lib/api/types';

const CHOICE_KEYS: ChoiceKey[] = ['A', 'B', 'C', 'D'];

// jsPDF's built-in Helvetica cannot draw these.
const PDF_REPLACEMENTS: Record<string, string> = {
  '²': '^2',
  '³': '^3',
  '⁴': '^4',
  'ˣ': '^x',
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
const GRAPH_WIDTH = 300;
const DIAGRAM_WIDTH = 220;
const FIGURE_FALLBACK = '[Figure: see the online version]';

interface FigureImage {
  data: string;
  width: number;
  height: number;
  title?: string; // graph titles are HTML outside the SVG
}

// Rasterizes an on-screen figure; the SVG has to be made self-contained to load as an image.
async function rasterize(svg: SVGSVGElement, targetWidth: number): Promise<FigureImage> {
  const { width, height } = svg.viewBox.baseVal;
  const clone = svg.cloneNode(true) as SVGSVGElement;
  clone.setAttribute('font-family', 'Helvetica, Arial, sans-serif');
  clone.setAttribute('width', String(width));
  clone.setAttribute('height', String(height));
  const markup = new XMLSerializer().serializeToString(clone);

  const image = new Image();
  await new Promise<void>((resolve, reject) => {
    image.onload = () => resolve();
    image.onerror = () => reject(new Error('Could not load the figure'));
    image.src = `data:image/svg+xml;charset=utf-8,${encodeURIComponent(markup)}`;
  });

  const canvas = document.createElement('canvas');
  canvas.width = width * 2;
  canvas.height = height * 2;
  const context = canvas.getContext('2d');
  if (!context) throw new Error('Canvas is unavailable');
  context.fillStyle = '#ffffff';
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.drawImage(image, 0, 0, canvas.width, canvas.height);

  return {
    data: canvas.toDataURL('image/png'),
    width: targetWidth,
    height: (targetWidth * height) / width,
  };
}

// One entry per figure of the question, null where it could not be captured.
async function captureFigures(q: SATQuestion): Promise<(FigureImage | null)[]> {
  const figures = [
    ...(q.graph ? [{ width: GRAPH_WIDTH, title: q.graph.title }] : []),
    ...(q.diagram ? [{ width: DIAGRAM_WIDTH, title: undefined }] : []),
  ];

  return Promise.all(
    figures.map(async ({ width, title }, i) => {
      try {
        // Cards render the graph before the diagram, so DOM order matches the list above.
        const wrapper = document.querySelectorAll(`[data-figure-for="${CSS.escape(q.id)}"]`)[i];
        const svg = wrapper?.querySelector('svg');
        if (!svg) return null;
        return { ...(await rasterize(svg, width)), title };
      } catch (error) {
        console.error('Figure export failed', error);
        return null;
      }
    }),
  );
}

async function exportToPDF(questions: SATQuestion[]) {
  // Captured up front so the cards cannot change halfway through the layout.
  const figures = await Promise.all(questions.map(captureFigures));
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

  const drawFigure = (figure: FigureImage | null) => {
    if (!figure) {
      write(FIGURE_FALLBACK, { indent: 18 });
      return;
    }
    if (figure.title) write(figure.title, { bold: true, indent: 18 });
    if (y + figure.height > bottom) {
      doc.addPage();
      y = MARGIN;
    }
    try {
      // y is a text baseline, so the image starts a little above it.
      const x = MARGIN + (width - figure.width) / 2;
      doc.addImage(figure.data, 'PNG', x, y - 8, figure.width, figure.height, undefined, 'FAST');
      y += figure.height + LINE_HEIGHT;
    } catch (error) {
      console.error('Figure export failed', error);
      write(FIGURE_FALLBACK, { indent: 18 });
    }
  };

  questions.forEach((q, i) => {
    // Tables and figures go above the text, as on screen, so the number gets its own line.
    const hasLead = Boolean(q.table || q.graph || q.diagram || q.visual);
    if (hasLead) {
      const rows = q.table ? q.table.rows.length + 1 : 0;
      const figureHeight = figures[i].reduce((sum, f) => sum + (f ? f.height + LINE_HEIGHT * 2 : LINE_HEIGHT), 0);
      // Keep the number on the same page as what it introduces.
      if (y > MARGIN && y + LINE_HEIGHT * (rows + 2) + figureHeight > bottom) {
        doc.addPage();
        y = MARGIN;
      }
      write(`${i + 1}.`, { bold: true });
    }
    if (q.table) {
      [q.table.headers, ...q.table.rows].forEach((row) => write(row.join(' | '), { indent: 18 }));
      y += LINE_HEIGHT / 2;
    }
    figures[i].forEach(drawFigure);
    if (!q.graph && !q.diagram && q.visual) write(`[Figure] ${q.visual}`, { indent: 18 });
    write(hasLead ? q.question : `${i + 1}. ${q.question}`);
    if (q.equation) write(q.equation, { indent: 18 });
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
    // Descriptions can state the answer, so they only appear here.
    [q.graph, q.diagram].forEach((figure) => {
      if (figure) write(`Figure: ${figure.description}`, { indent: 18 });
    });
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
