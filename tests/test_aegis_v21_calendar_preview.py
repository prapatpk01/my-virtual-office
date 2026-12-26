import unittest
from datetime import datetime, timezone
from trading import aegis
class CalendarPreview(unittest.TestCase):
    def test_real_timezone_alias_winter_and_summer(self):
        raw = 'BEGIN:VCALENDAR\nBEGIN:VEVENT\nSUMMARY:Consumer Price Index\nDTSTART;TZID=US-Eastern:20270113T083000\nEND:VEVENT\nBEGIN:VEVENT\nSUMMARY:Producer Price Index\nDTSTART;TZID=US-Eastern:20270714T083000\nEND:VEVENT\nEND:VCALENDAR'
        dates=[datetime.fromtimestamp(x.at,timezone.utc).hour for x in aegis.parse_bls_ics(raw)]
        self.assertEqual(dates,[13,12])
    def test_verified_macro_and_exceptions(self):
        _, ev=aegis.official_snapshot()
        local=[(x.title,datetime.fromtimestamp(x.at,aegis.ZoneInfo('America/New_York'))) for x in ev]
        decision=[x for n,x in local if n.startswith('FOMC decision')]
        self.assertEqual(len(decision),7)
        self.assertFalse(any(x.month==10 for x in decision))
        self.assertTrue(any(x.month==11 and x.day==17 for x in decision))
        oil=[x for n,x in local if n.startswith('EIA')]
        self.assertTrue(any(x.month==7 and x.day==8 and x.hour==12 for x in oil))
        self.assertFalse(any(x.month==7 and x.day==7 for x in oil))
        self.assertTrue(any(n.startswith('PCE') and x.month==12 and x.day==22 for n,x in local))
    def test_official_sec_path(self):
        self.assertEqual(aegis.SEC_NEWS_URL,'https://www.sec.gov/news/pressreleases.rss')
