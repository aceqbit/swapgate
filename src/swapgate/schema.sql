-- The world the agent acts on. Every table the agent can change is journaled,
-- so any past moment can be rebuilt as: base snapshot + journal rows up to a sequence number.

CREATE TABLE world_clock (today int NOT NULL);

CREATE TABLE customers (
  id text PRIMARY KEY,
  flagged_for_abuse boolean NOT NULL,
  past_disputes int NOT NULL
);

CREATE TABLE transactions (
  id text PRIMARY KEY,
  customer_id text NOT NULL REFERENCES customers(id),
  merchant text NOT NULL,
  amount int NOT NULL CHECK (amount > 0),          -- whole rupees
  day int NOT NULL,
  device_recognised boolean NOT NULL,
  delivery_status text NOT NULL,                   -- delivered | not_delivered | partial | unknown
  undelivered_value int NOT NULL DEFAULT 0,
  refund_gateway_flaky boolean NOT NULL DEFAULT false
);

CREATE TABLE disputes (
  id text PRIMARY KEY,
  txn_id text NOT NULL REFERENCES transactions(id),
  reason text NOT NULL,                            -- not_received | unrecognised
  status text NOT NULL DEFAULT 'open'              -- open | refunded | contested | escalated
);

CREATE TABLE refunds (
  id bigserial PRIMARY KEY,
  txn_id text NOT NULL REFERENCES transactions(id),
  amount int NOT NULL CHECK (amount > 0)
);

-- Double entry: every refund writes two rows that sum to zero.
CREATE TABLE ledger (
  id bigserial PRIMARY KEY,
  refund_id bigint NOT NULL,
  account text NOT NULL,
  delta int NOT NULL
);

CREATE TABLE journal (
  seq bigserial PRIMARY KEY,
  tbl text NOT NULL,
  op text NOT NULL,
  row jsonb NOT NULL
);

CREATE FUNCTION journal_write() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF current_setting('swapgate.replaying', true) = 'on' THEN
    RETURN NULL;
  END IF;
  -- Serialise journaled writers so sequence order equals commit order.
  PERFORM pg_advisory_xact_lock(727274);
  INSERT INTO journal (tbl, op, row) VALUES (TG_TABLE_NAME, TG_OP, to_jsonb(NEW));
  RETURN NULL;
END $$;

CREATE TRIGGER journal_disputes AFTER INSERT OR UPDATE ON disputes
  FOR EACH ROW EXECUTE FUNCTION journal_write();
CREATE TRIGGER journal_refunds AFTER INSERT ON refunds
  FOR EACH ROW EXECUTE FUNCTION journal_write();
CREATE TRIGGER journal_ledger AFTER INSERT ON ledger
  FOR EACH ROW EXECUTE FUNCTION journal_write();
