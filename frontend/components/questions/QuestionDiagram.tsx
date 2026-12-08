import type {
  DiagramPoint,
  DiagramShape,
  QuestionDiagram as QuestionDiagramData,
} from '@/lib/api/types';

const MAX_WIDTH = 420;
const MIN_WIDTH = 260; // room for the scale note, and keeps narrow solids from being blown up in the PDF
const MAX_FIGURE_HEIGHT = 300;
const PADDING = 24; // labels are centered on their point, so they can spill past `view`
const NOTE_HEIGHT = 20;
const INK = '#111827';
const SHADE = '#dbeafe';
const NOTE_COLOR = '#6b7280';
const FONT_SIZE = 14;
const RIGHT_ANGLE_SIZE = 10;
const ANGLE_RADIUS = 16;
const DASH = '6 4';
// White outline so text stays readable on top of edges.
const HALO = { stroke: '#ffffff', strokeWidth: 3, paintOrder: 'stroke' } as const;

type Project = (point: DiagramPoint) => DiagramPoint;

// Screen-space unit vector, or null when the two points coincide.
function direction([ax, ay]: DiagramPoint, [bx, by]: DiagramPoint): DiagramPoint | null {
  const length = Math.hypot(bx - ax, by - ay);
  return length > 0 ? [(bx - ax) / length, (by - ay) / length] : null;
}

function renderShape(shape: DiagramShape, key: number, project: Project, scale: number) {
  switch (shape.type) {
    case 'polygon':
      return (
        <polygon
          key={key}
          points={shape.points.map((p) => project(p).join(',')).join(' ')}
          fill={shape.shaded ? SHADE : 'none'}
        />
      );
    case 'segment': {
      const [x1, y1] = project(shape.from);
      const [x2, y2] = project(shape.to);
      return (
        <line key={key} x1={x1} y1={y1} x2={x2} y2={y2} strokeDasharray={shape.dashed ? DASH : undefined} />
      );
    }
    case 'circle': {
      const [cx, cy] = project(shape.center);
      return (
        <circle key={key} cx={cx} cy={cy} r={shape.radius * scale} fill={shape.shaded ? SHADE : 'none'} />
      );
    }
    case 'ellipse': {
      const [cx, cy] = project(shape.center);
      return (
        <ellipse
          key={key}
          cx={cx}
          cy={cy}
          rx={shape.rx * scale}
          ry={shape.ry * scale}
          strokeDasharray={shape.dashed ? DASH : undefined}
        />
      );
    }
    case 'arc': {
      const [cx, cy] = project(shape.center);
      const r = shape.radius * scale;
      const turn = (((shape.end_deg - shape.start_deg) % 360) + 360) % 360;
      const sweep = turn === 0 && shape.end_deg !== shape.start_deg ? 360 : turn;
      if (sweep === 360) {
        return <circle key={key} cx={cx} cy={cy} r={r} fill={shape.shaded ? SHADE : 'none'} />;
      }
      const at = (degrees: number) => {
        const radians = (degrees * Math.PI) / 180;
        return `${cx + r * Math.cos(radians)},${cy - r * Math.sin(radians)}`;
      };
      // The y flip keeps "counterclockwise" visually, which in SVG is sweep-flag 0.
      const arc = `A ${r} ${r} 0 ${sweep > 180 ? 1 : 0} 0 ${at(shape.start_deg + sweep)}`;
      const wedge = `M ${cx},${cy} L ${at(shape.start_deg)} ${arc} Z`;
      return (
        <g key={key}>
          {shape.shaded && <path d={wedge} fill={SHADE} stroke="none" />}
          <path d={shape.sector ? wedge : `M ${at(shape.start_deg)} ${arc}`} />
        </g>
      );
    }
    case 'point': {
      const [cx, cy] = project(shape.at);
      return <circle key={key} cx={cx} cy={cy} r={3} fill={INK} stroke="none" />;
    }
    case 'right_angle':
    case 'angle_mark': {
      const vertex = project(shape.vertex);
      const a = direction(vertex, project(shape.toward_a));
      const b = direction(vertex, project(shape.toward_b));
      if (!a || !b) return null;
      const [x, y] = vertex;
      const size = shape.type === 'right_angle' ? RIGHT_ANGLE_SIZE : ANGLE_RADIUS;
      const start = `${x + size * a[0]},${y + size * a[1]}`;
      const end = `${x + size * b[0]},${y + size * b[1]}`;
      const d =
        shape.type === 'right_angle'
          ? `M ${start} L ${x + size * (a[0] + b[0])},${y + size * (a[1] + b[1])} L ${end}`
          : // The sign of the cross product picks the sweep through the smaller angle.
            `M ${start} A ${size} ${size} 0 0 ${a[0] * b[1] - a[1] * b[0] > 0 ? 1 : 0} ${end}`;
      return <path key={key} d={d} strokeWidth={1.5} />;
    }
  }
}

export function QuestionDiagram({ diagram }: { diagram: QuestionDiagramData }) {
  const [xMin, yMin, xMax, yMax] = diagram.view;
  const viewWidth = xMax - xMin;
  const viewHeight = yMax - yMin;
  if (![viewWidth, viewHeight].every((v) => Number.isFinite(v) && v > 0)) return null;

  // One scale for both axes so the figure is not distorted.
  const scale = Math.min((MAX_WIDTH - PADDING * 2) / viewWidth, MAX_FIGURE_HEIGHT / viewHeight);
  const width = Math.max(MIN_WIDTH, viewWidth * scale + PADDING * 2);
  const figureHeight = viewHeight * scale + PADDING * 2;
  const height = figureHeight + (diagram.not_to_scale ? NOTE_HEIGHT : 0);
  const left = (width - viewWidth * scale) / 2;
  const project: Project = ([x, y]) => [left + (x - xMin) * scale, PADDING + (yMax - y) * scale];

  return (
    <figure className="mx-auto w-full" style={{ maxWidth: width }}>
      {/* No pointer events: otherwise hovering shows <title> as a tooltip, and it can give answers away. */}
      <svg
        viewBox={`0 0 ${width} ${height}`}
        width="100%"
        role="img"
        aria-label={diagram.description}
        fontSize={FONT_SIZE}
        fill={INK}
        style={{ pointerEvents: 'none' }}
      >
        <title>{diagram.description}</title>
        <g fill="none" stroke={INK} strokeWidth={2} strokeLinejoin="round" strokeLinecap="round">
          {diagram.shapes.map((shape, i) => renderShape(shape, i, project, scale))}
        </g>
        <g textAnchor="middle" {...HALO}>
          {diagram.labels?.map((label, i) => {
            const [x, y] = project(label.at);
            return (
              // dy centers the text; dominantBaseline is unreliable when the SVG is rasterized.
              <text key={i} x={x} y={y} dy="0.35em" fontStyle={label.italic ? 'italic' : undefined}>
                {label.text}
              </text>
            );
          })}
        </g>
        {diagram.not_to_scale && (
          <text x={width / 2} y={height - 6} textAnchor="middle" fontSize={12} fill={NOTE_COLOR}>
            Note: Figure not drawn to scale.
          </text>
        )}
      </svg>
    </figure>
  );
}
