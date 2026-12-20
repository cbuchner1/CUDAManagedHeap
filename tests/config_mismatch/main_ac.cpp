// SPDX-License-Identifier: MIT
//
// Copyright (C) 2026 Christian Buchner

int a();
int c();
int main() { return a() == 16384 && c() == 16 ? 0 : 1; }
