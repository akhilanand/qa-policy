---
id: DP-02
title: Data Protection Policy
owner: Legal
version: "2.5"
effective_date: 2026-01-15
governs: []
applies_to: [Restricted, Confidential, Internal]
references: [RT-03]
---

## 1. Data classes
Larkfield uses four data classes: Public, Internal, Confidential and Restricted. Restricted covers salaries, bank details, government identifiers and authentication secrets. Confidential covers customer records, contracts and unpublished financial results. Data with no label is treated as Confidential until its owner classifies it.

## 2. Encryption
Confidential and Restricted data is encrypted in transit with TLS 1.2 or later and at rest with AES-256. Encryption keys for Restricted data are rotated every 90 days. Keys for Confidential data are rotated once a year.

## 3. Sharing outside the company
Restricted data may not leave the company without written approval from Legal. Confidential data may be shared externally only under a signed non-disclosure agreement. Public links to either class are prohibited.

## 4. Use in test environments
Production data classed as Restricted is never copied to a test environment. Confidential data may be used for testing only after it has been masked.

## 5. Individual rights requests
Requests from individuals to see, correct or delete their personal data go to Legal. Legal responds within 30 calendar days. A deletion request does not override a legal hold under RT-03.
