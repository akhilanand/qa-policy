---
id: CM-06
title: Change Management Policy
owner: Platform
version: "3.0"
effective_date: 2026-04-01
governs: [payroll, ledger, relay, keystone]
applies_to: []
references: [IR-04]
---

## 1. Tier 1 systems
Payroll, Ledger, Relay Integration Bus and Keystone Identity are tier 1 systems. The rules in this policy apply to every production change on them.

## 2. Standard changes
A standard change needs one peer review and approval from the system owner. It is announced to the owners of dependent systems at least 2 business days ahead.

## 3. Emergency changes
An emergency change may go ahead with verbal approval from the on-call Platform lead. The change record is completed within 24 hours and the change is reviewed at the next weekly change meeting.

## 4. Freeze periods
Production changes are frozen during the last 3 business days of each month and from 20 December to 2 January. Only emergency changes are allowed during a freeze.

## 5. Rollback
Every change has a tested rollback plan. If error rates double within 30 minutes of release, the change is rolled back without waiting for a diagnosis.
