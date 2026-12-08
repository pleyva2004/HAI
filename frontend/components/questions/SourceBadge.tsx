import { Badge } from '@/components/ui/badge';
import { DEMO_MODE } from '@/lib/config';

interface SourceBadgeProps {
  isReal: boolean;
}

export function SourceBadge({ isReal }: SourceBadgeProps) {
  if (isReal) {
    return (
      <Badge className="bg-amber-100 text-amber-800 border-amber-300">
        {/* The demo bank holds sample questions, not official SAT items. */}
        {DEMO_MODE ? 'Question Bank' : 'Official SAT'}
      </Badge>
    );
  }

  return (
    <Badge variant="outline" className="bg-blue-50 text-blue-700 border-blue-300">
      AI Generated
    </Badge>
  );
}
