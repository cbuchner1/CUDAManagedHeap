// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

int shared_a();
int main() { return shared_a() == 16384 ? 0 : 1; }
