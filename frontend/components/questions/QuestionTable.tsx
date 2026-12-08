import type { QuestionTable as QuestionTableData } from '@/lib/api/types';

// Matches values such as 12, -3.5, 1,200, $40 and 75%.
const NUMERIC = /^[-−+]?\$?(\d[\d,]*(\.\d+)?|\.\d+)%?$/;

export function QuestionTable({ table }: { table: QuestionTableData }) {
  return (
    <figure>
      <div className="overflow-x-auto">
        <table className="mx-auto border-collapse text-sm text-gray-900">
          <thead>
            <tr className="bg-gray-100">
              {table.headers.map((header, i) => (
                <th key={i} className="border border-gray-300 px-3 py-2 text-center font-bold">
                  {header}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {table.rows.map((row, i) => {
              const isTotal = i === table.rows.length - 1 && row[0]?.startsWith('Total');
              return (
                <tr key={i} className={isTotal ? 'font-bold' : undefined}>
                  {row.map((cell, j) => (
                    <td
                      key={j}
                      className={`border border-gray-300 px-3 py-2 ${
                        NUMERIC.test(cell.trim()) ? 'text-center' : 'text-left'
                      }`}
                    >
                      {cell}
                    </td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      {table.caption && (
        <figcaption className="mt-2 text-center text-xs text-gray-500">{table.caption}</figcaption>
      )}
    </figure>
  );
}
