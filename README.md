# Matcha Stock Monitor

Prosty skrypt w Pythonie, ktory monitoruje sklepy z matcha ceremonialna
i wysyla alert, gdy produkt wraca do sprzedazy.

Monitorowane sklepy:
- ouritsumatcha.pl
- lunetea.pl
- oromatcha.com

## Instalacja

```bash
pip install requests beautifulsoup4
```

## Konfiguracja

Otworz `matcha_monitor.py` i uzupelnij co najmniej jeden kanal powiadomien
(email SMTP, Telegram albo Discord webhook). Logi w konsoli dzialaja zawsze.

## Uruchomienie

```bash
python matcha_monitor.py
```

Skrypt sprawdza sklepy co 30 minut. Pierwszy przebieg zapisuje stan bazowy
do `matcha_state.json`; alerty leca dopiero przy przejsciu z "brak" na
"dostepny". Zatrzymanie: `Ctrl+C`.

## Uwagi

- Filtruje produkty po slowach `ceremonial` / `ceremonialn` w nazwie.
- Nie zmniejszaj interwalu ponizej kilku minut - to male sklepy.
- Jezeli scraper przestanie cokolwiek znajdowac, sklep zmienil HTML -
  popraw selektory w odpowiedniej funkcji `scrape_*`.
