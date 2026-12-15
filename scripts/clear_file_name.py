import argparse
from pathlib import Path


# def clear_trimmed(directory: Path, pattern: str = "*_trimmed.npz", dry_run: bool = True) -> None:
#     matches = sorted(directory.glob(pattern))
#     if not matches:
#         print(f"No files matching '{pattern}' found in {directory.resolve()}")
#         return

#     for path in matches:
#         if dry_run:
#             print(f"[DRY RUN] Would remove: {path}")
#         else:
#             path.unlink()
#             print(f"[REMOVED] {path}")

#     print(f"\nTotal matched: {len(matches)} ({'dry-run' if dry_run else 'deleted'})")

def rename_trimmed(
    directory: Path,
    pattern: str = "*_trimmed.npz",
    dry_run: bool = True,
    overwrite: bool = False,
) -> None:
    matches = sorted(directory.glob(pattern))
    if not matches:
        print(f"No files matching '{pattern}' found in {directory.resolve()}")
        return

    renamed_count = 0
    skipped_count = 0

    for path in matches:
        target = path.with_name(path.name.replace("_trimmed", "", 1))
        if target == path:
            print(f"[SKIPPED] Name unchanged: {path}")
            skipped_count += 1
            continue

        if target.exists() and not overwrite:
            print(f"[SKIPPED] Target already exists: {target}")
            skipped_count += 1
            continue

        if dry_run:
            action = "Would overwrite" if target.exists() else "Would rename"
            print(f"[DRY RUN] {action}: {path} -> {target}")
            renamed_count += 1
        else:
            if overwrite:
                path.replace(target)
            else:
                path.rename(target)
            print(f"[RENAMED] {path} -> {target}")
            renamed_count += 1

    mode = "dry-run" if dry_run else "applied"
    print(f"\nTotal matched: {len(matches)} | {mode}: {renamed_count} | skipped: {skipped_count}")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rename *_trimmed.npz episode files by removing '_trimmed'.")
    parser.add_argument("dir", nargs="?", default=".", help="Target directory (default: current directory)")
    parser.add_argument("--pattern", default="*_trimmed.npz", help="Glob pattern (default: *_trimmed.npz)")
    parser.add_argument("--force", action="store_true", help="Actually rename files instead of dry-run")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing target files when renaming")
    args = parser.parse_args()

    # clear_trimmed(Path(args.dir), pattern=args.pattern, dry_run=not args.force)
    
    rename_trimmed(
        Path(args.dir),
        pattern=args.pattern,
        dry_run=not args.force,
        overwrite=args.overwrite,
    )