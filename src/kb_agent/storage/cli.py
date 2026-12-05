"""Developer entry point for explicit catalog initialization and anonymous counts."""

import argparse
import json

from kb_agent.storage.catalog import Catalog
from kb_agent.storage.database import StorageError
from kb_agent.storage.postgres import DEFAULT_DSN_ENV, write_binding


def main(argv=None):
    parser = argparse.ArgumentParser(description="M2 元数据底座；不扫描资料或启动模型")
    parser.add_argument("operation", choices=("init", "status", "bind"))
    parser.add_argument("--data-dir", required=True, help="显式数据目录，数据库放在其 storage/ 下")
    parser.add_argument("--schema", help="bind：PostgreSQL 的 schema，默认由目录算出")
    parser.add_argument("--dsn-env", default=DEFAULT_DSN_ENV, help="bind：存连接地址的环境变量名")
    args = parser.parse_args(argv)
    try:
        if args.operation == "bind":
            # Names the schema; `init` creates it. A library with content moves by
            # scripts/migrate_to_postgres.py instead.
            print(json.dumps(write_binding(args.data_dir, args.schema, args.dsn_env)))
            return 0
        with Catalog(args.data_dir, initialize=args.operation == "init") as catalog:
            print(json.dumps(catalog.summary()))
        return 0
    except StorageError as exc:
        print(json.dumps({"error": exc.code}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
