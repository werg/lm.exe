"""Comprehensive unit and integration tests for Wave 7 SQL execution runtime."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

_REPO_ROOT = Path(__file__).resolve().parents[2]
_TRAINING_DIR = str(_REPO_ROOT / "training")
if _TRAINING_DIR not in sys.path:
    sys.path.insert(0, _TRAINING_DIR)

from tinker_js.adapter import _supervised_action_kind  # noqa: E402
from tinker_js.metrics import EVAL_BUCKETS, task_eval_bucket  # noqa: E402
from tinker_js.runner import Bridge, export_dataset, implementation_identity, load_config, rollout  # noqa: E402
from tinker_sql.execution import (  # noqa: E402
    DB_INDEX_LOOKUP_OPERATION,
    DB_SCAN_TABLE_OPERATION,
    DB_TABLE_STATS_OPERATION,
    SQL_ONDEMAND_TOOLS,
    TINKER_SQL_EXECUTION_SCHEMA,
    audit_sql_conversation,
    audit_sql_supervision,
    create_sql_session,
    export_sql_example,
    has_top_level_order_by,
    parse_sql_action,
    prepare_sql_task,
    readable_messages_from_sql,
    split_sql_statements,
)


def _sample_inline_task(*, ordered: bool = True, include_null_ban: bool = False) -> dict:
    banned_rows = [[2], [None]] if include_null_ban else [[2]]
    order_clause = " ORDER BY u.id" if ordered else ""
    return {
        "id": f"sql-test-inline-{'ord' if ordered else 'unord'}-{'null' if include_null_ban else 'clean'}",
        "family": "sql-test-users-3vl",
        "language": "sql",
        "sqlMode": "inline",
        "worldMode": "readonly",
        "schema": (
            "CREATE TABLE users (id INTEGER PRIMARY KEY, name TEXT NOT NULL, score REAL);\n"
            "CREATE TABLE banned (user_id INTEGER);"
        ),
        "initialTables": {
            "users": {
                "columns": ["id", "name", "score"],
                "rows": [[1, "Alice", 9.5], [2, "Bob", 7.0], [3, "Cara", 8.25]],
            },
            "banned": {
                "columns": ["user_id"],
                "rows": banned_rows,
            },
        },
        "query": f"SELECT u.id, u.name, u.score FROM users u WHERE u.id NOT IN (SELECT user_id FROM banned){order_clause};",
        "features": ["sql", "null-3vl"],
        "tier": 2,
        "metadata": {"pairId": "pair-null-3vl"},
    }


def _sample_window_cte_task() -> dict:
    return {
        "id": "sql-test-recursive-window",
        "family": "sql-test-org-tree",
        "language": "sql",
        "sqlMode": "inline",
        "worldMode": "readonly",
        "schema": (
            "CREATE TABLE emp (id INTEGER PRIMARY KEY, name TEXT NOT NULL, mgr_id INTEGER, salary INTEGER NOT NULL);"
        ),
        "initialTables": {
            "emp": {
                "columns": ["id", "name", "mgr_id", "salary"],
                "rows": [
                    [1, "CEO", None, 300],
                    [2, "VP1", 1, 200],
                    [3, "VP2", 1, 200],
                    [4, "IC1", 2, 120],
                    [5, "IC2", 2, 150],
                ],
            }
        },
        "query": (
            "WITH RECURSIVE tree(id, name, depth, salary) AS (\n"
            "  SELECT id, name, 0, salary FROM emp WHERE mgr_id IS NULL\n"
            "  UNION ALL\n"
            "  SELECT e.id, e.name, t.depth + 1, e.salary FROM emp e JOIN tree t ON e.mgr_id = t.id\n"
            ")\n"
            "SELECT name, depth, salary,\n"
            "       DENSE_RANK() OVER (PARTITION BY depth ORDER BY salary DESC) AS drnk,\n"
            "       SUM(salary) OVER (ORDER BY depth, id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_sal\n"
            "FROM tree ORDER BY depth, id;"
        ),
        "features": ["sql", "recursive-cte", "window"],
        "tier": 3,
    }


def _sample_stateful_dml_task(*, trigger_violation: bool = False) -> dict:
    amount = 500 if trigger_violation else 100
    return {
        "id": f"sql-test-ledger-{'err' if trigger_violation else 'ok'}",
        "family": "sql-test-ledger",
        "language": "sql",
        "sqlMode": "inline",
        "worldMode": "stateful",
        "schema": (
            "CREATE TABLE accounts (id INTEGER PRIMARY KEY, owner TEXT NOT NULL, balance INTEGER NOT NULL CHECK (balance >= 0));\n"
            "CREATE TABLE ledger (id INTEGER PRIMARY KEY AUTOINCREMENT, acct_id INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE, delta INTEGER NOT NULL);\n"
            "CREATE TRIGGER trg_acct_audit AFTER UPDATE OF balance ON accounts\n"
            "BEGIN\n"
            "  INSERT INTO ledger (acct_id, delta) VALUES (NEW.id, NEW.balance - OLD.balance);\n"
            "END;"
        ),
        "initialTables": {
            "accounts": {
                "columns": ["id", "owner", "balance"],
                "rows": [[1, "Alice", 250], [2, "Bob", 100]],
            },
            "ledger": {"columns": ["id", "acct_id", "delta"], "rows": []},
        },
        "query": (
            "BEGIN;\n"
            f"UPDATE accounts SET balance = balance - {amount} WHERE id = 1;\n"
            f"UPDATE accounts SET balance = balance + {amount} WHERE id = 2;\n"
            "COMMIT;\n"
            "SELECT id, owner, balance FROM accounts ORDER BY id;"
        ),
        "features": ["sql", "stateful-dml", "trigger", "transaction"],
        "tier": 3,
        "metadata": {"pairId": "pair-ledger-check"},
    }


def _sample_ondemand_task() -> dict:
    customers_rows = [
        [i, f"Cust-{i}", "EU" if i % 4 == 0 else ("US" if i % 4 == 1 else "APAC"), "gold" if i % 5 == 0 else "std"]
        for i in range(1, 61)
    ]
    products_rows = [
        [i, f"Prod-{i}", "electronics" if i % 3 == 0 else "books", 10 * i]
        for i in range(1, 31)
    ]
    orders_rows = []
    oid = 1
    for i in range(1, 121):
        cid = ((i * 7) % 60) + 1
        pid = ((i * 3) % 30) + 1
        status = "priority" if i in (4, 16, 28, 40) else ("shipped" if i % 2 == 0 else "pending")
        qty = (i % 3) + 1
        orders_rows.append([oid, cid, pid, status, qty])
        oid += 1

    return {
        "id": "sql-test-ondemand-batched-join",
        "family": "sql-test-ondemand-shop",
        "language": "sql",
        "sqlMode": "ondemand",
        "worldMode": "readonly",
        "schema": (
            "CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL, region TEXT NOT NULL, tier TEXT NOT NULL);\n"
            "CREATE INDEX idx_customers_region ON customers(region);\n"
            "CREATE TABLE products (id INTEGER PRIMARY KEY, title TEXT NOT NULL, category TEXT NOT NULL, price INTEGER NOT NULL);\n"
            "CREATE INDEX idx_products_category ON products(category);\n"
            "CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER NOT NULL REFERENCES customers(id), "
            "product_id INTEGER NOT NULL REFERENCES products(id), status TEXT NOT NULL, qty INTEGER NOT NULL);\n"
            "CREATE INDEX idx_orders_status ON orders(status);\n"
            "CREATE INDEX idx_orders_customer ON orders(customer_id);"
        ),
        "initialTables": {
            "customers": {"columns": ["id", "name", "region", "tier"], "rows": customers_rows},
            "products": {"columns": ["id", "title", "category", "price"], "rows": products_rows},
            "orders": {"columns": ["id", "customer_id", "product_id", "status", "qty"], "rows": orders_rows},
        },
        "query": (
            "SELECT o.id AS order_id, c.name AS customer, p.title AS product, o.qty * p.price AS total\n"
            "FROM orders o\n"
            "JOIN customers c ON c.id = o.customer_id\n"
            "JOIN products p ON p.id = o.product_id\n"
            "WHERE o.status = 'priority'\n"
            "ORDER BY o.id;"
        ),
        "teacherToolBatches": [
            [
                {"operation": "db.index_lookup", "arguments": ["orders", "idx_orders_status", {"status": "priority"}]},
                {"operation": "db.table_stats", "arguments": ["customers"]},
                {"operation": "db.table_stats", "arguments": ["products"]},
            ],
            [
                {
                    "operation": "db.index_lookup",
                    "arguments": [
                        "customers",
                        "PRIMARY",
                        {"id": {"$from_prev_values": {"table": "orders", "column": "customer_id"}}},
                    ],
                },
                {
                    "operation": "db.index_lookup",
                    "arguments": [
                        "products",
                        "PRIMARY",
                        {"id": {"$from_prev_values": {"table": "orders", "column": "product_id"}}},
                    ],
                },
            ],
        ],
        "features": ["sql", "ondemand-db", "batched-tool-calls"],
        "tier": 4,
    }


class TestSqlRuntime(unittest.TestCase):
    def test_sql_statement_splitting_with_triggers_and_order_by_detection(self):
        ddl = (
            "CREATE TABLE t (id INTEGER PRIMARY KEY, v INT);\n"
            "CREATE TRIGGER tr AFTER INSERT ON t BEGIN INSERT INTO log VALUES (NEW.id); UPDATE t SET v = v + 1 WHERE id = NEW.id; END;\n"
            "CREATE INDEX idx_t_v ON t(v);"
        )
        stmts = split_sql_statements(ddl)
        self.assertEqual(len(stmts), 3)
        self.assertIn("END", stmts[1])

        self.assertTrue(has_top_level_order_by("SELECT id FROM t ORDER BY id;"))
        self.assertFalse(has_top_level_order_by("SELECT id, ROW_NUMBER() OVER (ORDER BY id) FROM t;"))
        self.assertFalse(has_top_level_order_by("SELECT * FROM (SELECT id FROM t ORDER BY id) sub;"))
        self.assertTrue(
            has_top_level_order_by("SELECT id, ROW_NUMBER() OVER (ORDER BY id) AS rn FROM t ORDER BY rn DESC;")
        )

    def test_inline_query_ordered_and_unordered_multiset_and_null_3vl(self):
        # Clean NOT IN (ordered)
        t_clean = _sample_inline_task(ordered=True, include_null_ban=False)
        exported = export_sql_example(t_clean)
        self.assertEqual(exported["schema"], TINKER_SQL_EXECUTION_SCHEMA)
        self.assertTrue(exported["metadata"]["traceAudit"]["replayVerified"])
        prepared = prepare_sql_task(t_clean)
        self.assertEqual(prepared["outcome"]["value"]["rows"], [[1, "Alice", 9.5], [3, "Cara", 8.25]])

        # Ordered rejects swapped rows
        sess_ord = create_sql_session(prepared)
        res_bad_order = sess_ord.step(
            json.dumps({
                "type": "complete",
                "kind": "return",
                "value": {"columns": ["id", "name", "score"], "rows": [[3, "Cara", 8.25], [1, "Alice", 9.5]]},
            })
        )
        self.assertTrue(res_bad_order["done"])
        self.assertFalse(res_bad_order["grade"]["success"])
        self.assertEqual(res_bad_order["grade"]["failureCategory"], "wrong-rows")

        # Strict SQL type preservation (int 1 != float 1.0)
        sess_type = create_sql_session(prepared)
        res_bad_type = sess_type.step(
            json.dumps({
                "type": "complete",
                "kind": "return",
                "value": {"columns": ["id", "name", "score"], "rows": [[1.0, "Alice", 9.5], [3, "Cara", 8.25]]},
            })
        )
        self.assertFalse(res_bad_type["grade"]["success"])

        # Unordered accepts permuted rows (multiset equality)
        t_unord = _sample_inline_task(ordered=False, include_null_ban=False)
        prep_unord = prepare_sql_task(t_unord)
        self.assertFalse(prep_unord["ordered"])
        sess_unord = create_sql_session(prep_unord)
        res_perm = sess_unord.step(
            json.dumps({
                "type": "complete",
                "kind": "return",
                "value": {"columns": ["id", "name", "score"], "rows": [[3, "Cara", 8.25], [1, "Alice", 9.5]]},
            })
        )
        self.assertTrue(res_perm["done"])
        self.assertTrue(res_perm["grade"]["success"])

        # NULL 3VL counterfactual: adding NULL to banned flips NOT IN to 0 rows
        t_null = _sample_inline_task(ordered=True, include_null_ban=True)
        prep_null = prepare_sql_task(t_null)
        self.assertEqual(prep_null["outcome"]["value"]["rows"], [])

    def test_window_functions_and_recursive_cte(self):
        task = _sample_window_cte_task()
        exported = export_sql_example(task)
        self.assertTrue(exported["metadata"]["traceAudit"]["replayVerified"])
        prepared = prepare_sql_task(task)
        rows = prepared["outcome"]["value"]["rows"]
        # CEO(0,300,1,300), VP1(1,200,1,500), VP2(1,200,1,700), IC1(2,120,2,820), IC2(2,150,1,970)
        self.assertEqual(rows[0], ["CEO", 0, 300, 1, 300])
        self.assertEqual(rows[1], ["VP1", 1, 200, 1, 500])
        self.assertEqual(rows[2], ["VP2", 1, 200, 1, 700])
        self.assertEqual(rows[3], ["IC1", 2, 120, 2, 820])
        self.assertEqual(rows[4], ["IC2", 2, 150, 1, 970])
        # Verify EQP-grounded PLAN: and EXEC: appear in thinking
        thinking = exported["messages"][-1]["content"][0]["thinking"]
        self.assertIn("PLAN:", thinking)
        self.assertIn("EXEC:", thinking)

    def test_stateful_dml_triggers_constraints_and_rollback(self):
        # Success case: trigger populates ledger, balances update
        t_ok = _sample_stateful_dml_task(trigger_violation=False)
        exp_ok = export_sql_example(t_ok)
        self.assertTrue(exp_ok["metadata"]["traceAudit"]["replayVerified"])
        prep_ok = prepare_sql_task(t_ok)
        val_ok = prep_ok["outcome"]["value"]
        self.assertEqual(val_ok["rows"], [[1, "Alice", 150], [2, "Bob", 200]])
        self.assertEqual(set(val_ok["mutatedTables"].keys()), {"accounts", "ledger"})
        self.assertEqual(val_ok["mutatedTables"]["ledger"]["rows"], [[1, 1, -100], [2, 2, 100]])

        # Wrong mutatedTables must fail grading even if SELECT rows match
        sess_wrong_mut = create_sql_session(prep_ok)
        res_mut = sess_wrong_mut.step(
            json.dumps({
                "type": "complete",
                "kind": "return",
                "value": {
                    "columns": ["id", "owner", "balance"],
                    "rows": [[1, "Alice", 150], [2, "Bob", 200]],
                    "mutatedTables": {"accounts": val_ok["mutatedTables"]["accounts"]},
                },
            })
        )
        self.assertFalse(res_mut["grade"]["success"])
        self.assertEqual(res_mut["grade"]["failureCategory"], "mutated-tables-mismatch")

        # Constraint violation case: CHECK fails, transaction rolls back, mutatedTables == {}
        t_err = _sample_stateful_dml_task(trigger_violation=True)
        exp_err = export_sql_example(t_err)
        self.assertTrue(exp_err["metadata"]["traceAudit"]["replayVerified"])
        prep_err = prepare_sql_task(t_err)
        self.assertEqual(prep_err["outcome"]["kind"], "throw")
        self.assertEqual(prep_err["outcome"]["value"]["name"], "IntegrityError")
        self.assertEqual(prep_err["outcome"]["value"]["mutatedTables"], {})

    def test_savepoint_and_fk_cascade(self):
        task = {
            "id": "sql-test-savepoint-cascade",
            "family": "sql-test-sp",
            "language": "sql",
            "sqlMode": "inline",
            "worldMode": "stateful",
            "schema": (
                "CREATE TABLE parents (id INTEGER PRIMARY KEY, label TEXT);\n"
                "CREATE TABLE children (id INTEGER PRIMARY KEY, parent_id INTEGER REFERENCES parents(id) ON DELETE CASCADE, tag TEXT);"
            ),
            "initialTables": {
                "parents": {"columns": ["id", "label"], "rows": [[1, "A"], [2, "B"]]},
                "children": {"columns": ["id", "parent_id", "tag"], "rows": [[10, 1, "x"], [11, 2, "y"]]},
            },
            "query": (
                "BEGIN;\n"
                "INSERT INTO parents VALUES (3, 'C');\n"
                "SAVEPOINT sp1;\n"
                "DELETE FROM parents WHERE id = 1;\n"
                "ROLLBACK TO sp1;\n"
                "RELEASE sp1;\n"
                "DELETE FROM parents WHERE id = 2;\n"
                "COMMIT;\n"
                "SELECT id, parent_id, tag FROM children ORDER BY id;"
            ),
        }
        exp = export_sql_example(task)
        self.assertTrue(exp["metadata"]["traceAudit"]["replayVerified"])
        prep = prepare_sql_task(task)
        self.assertEqual(prep["outcome"]["value"]["rows"], [[10, 1, "x"]])
        self.assertEqual(prep["outcome"]["value"]["mutatedTables"]["parents"]["rows"], [[1, "A"], [3, "C"]])
        self.assertEqual(prep["outcome"]["value"]["mutatedTables"]["children"]["rows"], [[10, 1, "x"]])

    def test_ondemand_batched_multi_tool_calls_and_commutative_plans(self):
        task = _sample_ondemand_task()
        exported = export_sql_example(task)
        audit = exported["metadata"]["traceAudit"]
        self.assertTrue(audit["replayVerified"])
        self.assertEqual(audit["batchedToolTurns"], 2)
        self.assertEqual(audit["dbToolCalls"], 5)

        # Verify tool_declare contains ONLY db.* tools and NEVER db.explain_hint
        msgs = exported["messages"]
        tool_decl = json.loads(msgs[1]["content"])
        decl_names = [t["function"]["name"] for t in tool_decl]
        self.assertEqual(decl_names, list(SQL_ONDEMAND_TOOLS))
        self.assertNotIn("db.explain_hint", decl_names)

        # Verify initial prompt contains schema + catalog only, NO raw table rows
        user_msg = msgs[2]["content"]
        self.assertIn("customers (60 rows)", user_msg)
        self.assertNotIn("Cust-1", user_msg)
        self.assertNotIn("Prod-1", user_msg)

        # Verify Turn 1 emitted 3 batched tool_calls and received 3 matching role="tool" messages
        turn1 = msgs[3]
        self.assertEqual(turn1["role"], "assistant")
        self.assertEqual(len(turn1["tool_calls"]), 3)
        t1_ids = [tc["id"] for tc in turn1["tool_calls"]]
        obs_ids = [msgs[4 + i]["tool_call_id"] for i in range(3)]
        self.assertEqual(obs_ids, t1_ids)
        for i in range(3):
            self.assertEqual(msgs[4 + i]["role"], "tool")

        # Verify Turn 2 thinking cites ONLY strictly prior observations (orders), never future lookup counts
        turn2 = msgs[7]
        t2_thinking = turn2["content"][0]["thinking"]
        self.assertIn("Prior observations loaded (orders:4 rows)", t2_thinking)
        self.assertNotIn("customers:4 rows", t2_thinking)
        self.assertNotIn("products:4 rows", t2_thinking)

        # Commutative plan test: a completely different plan (full scan in reverse table order via JSON calls) PASSES!
        prepared = prepare_sql_task(task)
        sess = create_sql_session(prepared)
        step1 = sess.step(
            json.dumps({
                "type": "calls",
                "calls": [
                    {"operation": DB_SCAN_TABLE_OPERATION, "arguments": ["products", 0, 100], "toolCallId": "b1"},
                    {"operation": DB_SCAN_TABLE_OPERATION, "arguments": ["customers", 0, 100], "toolCallId": "b2"},
                    {"operation": DB_SCAN_TABLE_OPERATION, "arguments": ["orders", 0, 150], "toolCallId": "b3"},
                ],
            })
        )
        self.assertFalse(step1["done"])
        self.assertEqual(len(step1["messages"]), 3)
        self.assertEqual([m["tool_call_id"] for m in step1["messages"]], ["b1", "b2", "b3"])
        step2 = sess.step(
            json.dumps({
                "type": "complete",
                "kind": "return",
                "value": prepared["outcome"]["value"],
            })
        )
        self.assertTrue(step2["done"])
        self.assertTrue(step2["grade"]["success"])
        self.assertEqual(step2["grade"]["batchedToolTurns"], 1)
        self.assertEqual(step2["grade"]["dbToolCalls"], 3)
        sess.close()

        # Hallucinating answer with 0 DB data reads must be rejected!
        sess_noread = create_sql_session(prepared)
        res_noread = sess_noread.step(
            json.dumps({
                "type": "complete",
                "kind": "return",
                "value": prepared["outcome"]["value"],
            })
        )
        self.assertTrue(res_noread["done"])
        self.assertFalse(res_noread["grade"]["success"])
        self.assertEqual(res_noread["grade"]["failureCategory"], "missing-db-reads")
        sess_noread.close()

        # Undeclared cheat tool db.explain_hint must be rejected
        sess_cheat = create_sql_session(prepared)
        res_cheat = sess_cheat.step({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "type": "function", "function": {"name": "db.explain_hint", "arguments": '{"arguments":[]}'}}
            ],
        })
        self.assertTrue(res_cheat["done"])
        self.assertFalse(res_cheat["grade"]["success"])
        self.assertEqual(res_cheat["grade"]["failureCategory"], "incorrect-external-request")
        sess_cheat.close()

    def test_supervision_audit_and_causal_pairs(self):
        t1 = _sample_inline_task(ordered=True, include_null_ban=False)
        t2 = _sample_inline_task(ordered=True, include_null_ban=True)
        t3 = _sample_stateful_dml_task(trigger_violation=False)
        t4 = _sample_stateful_dml_task(trigger_violation=True)
        sup = audit_sql_supervision([t1, t2, t3, t4])
        self.assertTrue(sup["valid"])
        self.assertTrue(sup["allReplayed"])
        self.assertEqual(sup["causalDivergencesChecked"], 2)

    def test_live_bridge_python_worker_and_runner_integration(self):
        t_ondemand = _sample_ondemand_task()
        t_stateful = _sample_stateful_dml_task(trigger_violation=False)
        t_py = {
            "id": "py-smoke-0",
            "family": "py-smoke",
            "language": "py",
            "source": "def run(x):\n    return x * 3 + 1\n",
            "entry": "run",
            "args": [5],
        }
        with Bridge(_REPO_ROOT, timeout=30) as bridge:
            h_sql = bridge.request("health", language="sql")
            self.assertEqual(h_sql["schema"], TINKER_SQL_EXECUTION_SCHEMA)
            self.assertIn("sqlite", h_sql)

            # Export SQL & Py in same bridge
            exp_sql = bridge.request("export", task=t_ondemand, traceFormat="compact", reasoningChannel="thinking")
            self.assertTrue(exp_sql["metadata"]["traceAudit"]["replayVerified"])
            exp_stateful = bridge.request("export", task=t_stateful, traceFormat="compact", reasoningChannel="thinking")
            self.assertTrue(exp_stateful["metadata"]["traceAudit"]["replayVerified"])
            exp_py = bridge.request("export", task=t_py, traceFormat="compact", reasoningChannel="thinking")
            self.assertTrue(exp_py["metadata"]["traceAudit"]["replayVerified"])

            # Live rollout replay through runner.rollout with a scripted teacher double
            teacher_msgs = [m for m in exp_sql["messages"] if m.get("role") == "assistant"]

            class _TeacherAdapter:
                backend_name = "teacher-double"

                def __init__(self, turns):
                    self._turns = list(turns)
                    self._idx = 0

                def sample(self, messages, **_kwargs):
                    msg = self._turns[self._idx]
                    self._idx += 1
                    return {
                        "message": msg,
                        "token_ids": [1, 2, 3],
                        "logprobs": [-0.1, -0.1, -0.1],
                        "prompt_tokens": [10, 11],
                        "complete": True,
                        "stop_reason": "stop",
                    }

            cfg = load_config()
            rec = rollout(bridge, _TeacherAdapter(teacher_msgs), exp_sql["task"], cfg, seed=17)
            self.assertTrue(rec["grade"]["success"])
            self.assertEqual(rec["grade"]["batchedToolTurns"], 2)
            self.assertEqual(rec["grade"]["dbToolCalls"], 5)

            # Mixed audit across SQL + Py
            mixed_audit = bridge.request("audit", tasks=[t_ondemand, t_py], options={"formats": ["compact"]})
            self.assertTrue(mixed_audit["valid"])
            self.assertTrue(mixed_audit["allReplayed"])

        # Metrics bucket & adapter action classifier & implementation_identity
        self.assertIn("sql", EVAL_BUCKETS)
        self.assertEqual(task_eval_bucket({"id": "sql-foo-1", "language": "sql"}), "sql")
        self.assertEqual(
            _supervised_action_kind('{"type":"complete","kind":"return","value":{"columns":["a"],"rows":[[1]]}}'),
            "completion",
        )
        self.assertEqual(
            _supervised_action_kind('{"type":"calls","calls":[{"operation":"db.table_stats","arguments":["t"]}]}'),
            "call_request",
        )
        ident = implementation_identity(_REPO_ROOT)
        self.assertGreater(ident["files"], 10)

    def test_preexported_dataset_loading_and_db_tool_operators_and_guards(self):
        # 1. Nondeterministic SQL functions are rejected
        bad_task = _sample_inline_task()
        bad_task["query"] = "SELECT RANDOM();"
        with self.assertRaises(TypeError):
            prepare_sql_task(bad_task)
        bad_task["query"] = "SELECT CURRENT_TIMESTAMP;"
        with self.assertRaises(TypeError):
            prepare_sql_task(bad_task)

        # 2. actions-only trace format strips narration cleanly and replays
        t_win = _sample_window_cte_task()
        exp_ao = export_sql_example(t_win, trace_format="actions-only")
        self.assertEqual(exp_ao["metadata"]["traceAudit"]["narrationLines"], 0)
        self.assertTrue(exp_ao["metadata"]["traceAudit"]["replayVerified"])

        # 3. db.index_lookup operators (BETWEEN, >=, LIKE, IN) and db.scan_table pagination
        od_prep = prepare_sql_task(_sample_ondemand_task())
        sess = create_sql_session(od_prep)
        step_ops = sess.step({
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "op_between",
                    "type": "function",
                    "function": {
                        "name": DB_INDEX_LOOKUP_OPERATION,
                        "arguments": json.dumps({"arguments": ["customers", "PRIMARY", {"id": {"op": "BETWEEN", "value": [1, 3]}}]}),
                    },
                },
                {
                    "id": "op_stats",
                    "type": "function",
                    "function": {
                        "name": DB_TABLE_STATS_OPERATION,
                        "arguments": json.dumps({"arguments": ["orders"]}),
                    },
                },
                {
                    "id": "op_scan",
                    "type": "function",
                    "function": {
                        "name": DB_SCAN_TABLE_OPERATION,
                        "arguments": json.dumps({"arguments": ["products", 0, 5]}),
                    },
                },
            ],
        })
        self.assertFalse(step_ops["done"])
        self.assertEqual(len(step_ops["messages"]), 3)
        b_obs = json.loads(step_ops["messages"][0]["content"])
        self.assertEqual(b_obs["status"], "fulfilled")
        self.assertEqual(b_obs["value"]["rowCount"], 3)
        st_obs = json.loads(step_ops["messages"][1]["content"])
        self.assertEqual(st_obs["value"]["rowCount"], 120)
        sc_obs = json.loads(step_ops["messages"][2]["content"])
        self.assertTrue(sc_obs["value"]["hasMore"])
        self.assertEqual(len(sc_obs["value"]["rows"]), 5)
        sess.close()

        # 4. Pre-exported SQL JSONL loads cleanly via runner.export_dataset without re-execution
        rows = [
            export_sql_example({
                **_sample_inline_task(),
                "id": f"sql-pre-{i}",
                "family": f"sql-fam-{i}",
                "query": f"SELECT u.id, u.name FROM users u WHERE u.id >= {i % 3 + 1} AND u.score > {i} ORDER BY u.id;",
            })
            for i in range(6)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            ds_file = tmp_path / "sql-pre.jsonl"
            ds_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            cfg = load_config(overrides={
                "dataset": str(ds_file),
                "holdout_fraction": 0.2,
                "validation_fraction": 0.2,
            })
            out_rows, manifest = export_dataset(_REPO_ROOT, cfg, tmp_path / "out", bridge=None)
            self.assertEqual(len(out_rows), 6)
            self.assertEqual(sum(manifest["counts"].values()), 6)
            self.assertTrue(all(r.get("language") == "sql" for r in out_rows))


if __name__ == "__main__":
    unittest.main()
