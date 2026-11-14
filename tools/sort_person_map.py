"""Sort an identity CSV alphabetically by collection, then subject_id."""
import argparse
import codecs
import csv
import io
from pathlib import Path
import tempfile


def sort_person_map(source, output=None):
    source = Path(source)
    output = Path(output) if output is not None else source
    original = source.read_bytes()
    reader = csv.DictReader(io.StringIO(original.decode('utf-8-sig'), newline=''))
    columns = ['collection', 'subject_id', 'person_id']
    if reader.fieldnames != columns:
        raise ValueError('Expected columns: collection,subject_id,person_id')
    rows = list(reader)
    if any(set(row) != set(columns) or any(value is None for value in row.values()) for row in rows):
        raise ValueError('Malformed CSV row; no output written')
    rows.sort(key=lambda row: (row['collection'].casefold(), row['subject_id'].casefold(),
                               row['collection'], row['subject_id']))
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=columns,
                            lineterminator='\r\n' if b'\r\n' in original else '\n')
    writer.writeheader()
    writer.writerows(rows)
    encoding = 'utf-8-sig' if original.startswith(codecs.BOM_UTF8) else 'utf-8'
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(buffer.getvalue().encode(encoding))
        if output.resolve() == source.resolve() and source.read_bytes() != original:
            raise ValueError('CSV changed while sorting; retry to preserve the latest edits')
        temporary.replace(output)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()
    return len(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('csv_path', type=Path)
    parser.add_argument('--output', type=Path, help='Write another file; default sorts the input in place')
    args = parser.parse_args()
    try:
        count = sort_person_map(args.csv_path, args.output)
    except (ValueError, OSError) as exc:
        parser.exit(1, f'Sort failed: {exc}\n')
    print(f'Sorted {count} rows by collection, then subject_id: {args.output or args.csv_path}')
