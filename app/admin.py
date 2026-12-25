"""Admin CLI.

  python -m app.admin create-license --note "trial: server X"   -> prints the key once
  python -m app.admin list-licenses
  python -m app.admin revoke npc_...
"""
from __future__ import annotations

import argparse

from .config import Settings
from .store import Store, generate_license_key, hash_key


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.admin")
    sub = parser.add_subparsers(dest="cmd", required=True)

    create = sub.add_parser("create-license")
    create.add_argument("--tier", default="pro_hosted", choices=["pro_hosted"],
                        help="only pro_hosted metered licenses are supported in v0.1")
    create.add_argument("--limit", type=int, default=None,
                        help="optional per-license monthly line limit (default: LINES_LIMIT_DEFAULT)")
    create.add_argument("--note", default="")

    sub.add_parser("list-licenses")

    revoke = sub.add_parser("revoke")
    revoke.add_argument("key")

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    store = Store(settings.db_path)

    if args.cmd == "create-license":
        key = generate_license_key()
        store.add_license(key, args.tier, args.note, lines_limit=args.limit)
        print(key)
    elif args.cmd == "list-licenses":
        for row in store.list_licenses():
            print(row["created_at"][:10], row["tier"], f'{row["lines_used"]:>6}',
                  row["key_hash"][:12], row["note"])
    elif args.cmd == "revoke":
        print("deleted" if store.delete_license(hash_key(args.key)) else "not found")
    store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
