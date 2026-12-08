'use client';

import Link from 'next/link';
import { usePathname } from 'next/navigation';
import { BookOpen, Search } from 'lucide-react';
import { DemoBanner } from '@/components/demo/DemoBanner';
import { DEMO_MODE } from '@/lib/config';
import { cn } from '@/lib/utils';

const NAV_LINKS = [
  { href: '/', label: 'Overview' },
  { href: '/demo', label: 'Live Demo' },
  { href: '/search', label: 'Search Bank', icon: Search },
];

export function Header() {
  const pathname = usePathname();
  // Static export may serve routes with a trailing slash.
  const currentPath = pathname.replace(/(.)\/$/, '$1');

  return (
    <header className="border-b bg-white sticky top-0 z-50">
      <div className="container mx-auto px-4 py-4 flex flex-wrap justify-between items-center gap-2">
        <Link href="/" className="flex items-center gap-2">
          <BookOpen className="w-6 h-6 text-blue-600" />
          <span className="text-xl font-bold">Hilltop AI Coach</span>
        </Link>

        <nav className="flex flex-wrap gap-1 sm:gap-4">
          {NAV_LINKS.map(({ href, label, icon: Icon }) => (
            <Link
              key={href}
              href={href}
              aria-current={currentPath === href ? 'page' : undefined}
              className={cn(
                'px-3 sm:px-4 py-2 rounded transition-colors flex items-center gap-2',
                currentPath === href ? 'bg-blue-50 text-blue-600 font-medium' : 'hover:bg-gray-100'
              )}
            >
              {Icon && <Icon className="w-4 h-4" />}
              {label}
            </Link>
          ))}
        </nav>
      </div>
      {DEMO_MODE && <DemoBanner />}
    </header>
  );
}
