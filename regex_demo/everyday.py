"""Generate everyday description-to-regex examples."""

import random
import string


def _descriptions(precise, medium, casual, extra=None):
    items = [precise, medium, casual]
    if extra:
        items.append(extra)
    return items


def _add(patterns, regex, positives, negatives, descriptions, category):
    patterns.append(
        {
            "regex": regex,
            "positives": positives,
            "negatives": negatives,
            "descriptions": descriptions,
            "category": category,
        }
    )


def build_everyday(seed=13, filler=0):
    """Everyday patterns. `filler` caps the synthetic H<n> hex tokens added at the end.

    v1 padded the set to 1,300 patterns with those tokens, which made them about half
    of all everyday patterns. v2 adds none by default.
    """
    rng = random.Random(seed)
    patterns = []

    # Five-digit and ZIP+4 forms, plus nearby postal shapes.
    _add(
        patterns,
        r"\d{5}",
        ["02139", "94107", "10001", "00000"],
        ["2139", "021390", "0213a", "02 139", ""],
        _descriptions(
            "exactly five digits",
            "a string of five digits and nothing else",
            "a zip code",
            "zip",
        ),
        "postal",
    )
    _add(
        patterns,
        r"\d{5}-\d{4}",
        ["02139-4307", "94107-1234", "10001-0001", "99999-9999"],
        ["02139", "021394307", "02139-430", "02139 4307"],
        _descriptions(
            "five digits, a hyphen, then four digits",
            "a ZIP+4 code with a hyphen",
            "zip plus four",
            "nine digit zip with a dash",
        ),
        "postal",
    )
    _add(
        patterns,
        r"\d{5}(?:-\d{4})?",
        ["02139", "02139-4307", "94107", "10001-0001"],
        ["2139", "02139-430", "02139-", "ABCDE"],
        _descriptions(
            "five digits, optionally followed by a hyphen and four digits",
            "a US ZIP code, with or without the plus-four part",
            "a zip code",
            "zip or zip+4",
        ),
        "postal",
    )

    # Dates with several separators and orders.
    date_forms = [
        (
            r"\d{4}-\d{2}-\d{2}",
            ["2024-01-09", "1999-12-31", "2000-02-29", "2026-07-04"],
            ["2024-1-09", "24-01-09", "2024/01/09", "2024-01-9"],
            "a date written as year-month-day with hyphens",
            "ISO date",
            "a date like 2024-01-09",
            "yyyy-mm-dd",
        ),
        (
            r"\d{2}/\d{2}/\d{4}",
            ["01/09/2024", "12/31/1999", "02/29/2000", "07/04/2026"],
            ["1/09/2024", "01-09-2024", "01/09/24", "01/09/2024 "],
            "a date written as month/day/year with slashes and zero padding",
            "slash date with four-digit year",
            "a date like 01/09/2024",
            "mm/dd/yyyy",
        ),
        (
            r"\d{2}-\d{2}-\d{4}",
            ["01-09-2024", "12-31-1999", "02-29-2000", "07-04-2026"],
            ["1-09-2024", "01/09/2024", "01-09-24", "01092024"],
            "a date written as month-day-year with hyphens and zero padding",
            "hyphen date with four-digit year",
            "a date like 01-09-2024",
            "mm-dd-yyyy",
        ),
        (
            r"\d{2}\.\d{2}\.\d{4}",
            ["09.01.2024", "31.12.1999", "29.02.2000", "04.07.2026"],
            ["9.01.2024", "09/01/2024", "09.01.24", "09.01.2024."],
            "a date written as day.month.year with dots and zero padding",
            "dotted date with four-digit year",
            "a date like 09.01.2024",
            "dd.mm.yyyy",
        ),
        (
            r"\d{4}/\d{2}/\d{2}",
            ["2024/01/09", "1999/12/31", "2000/02/29", "2026/07/04"],
            ["2024-01-09", "24/01/09", "2024/1/09", "2024/01/9"],
            "a date written as year/month/day with slashes and zero padding",
            "slash date starting with the year",
            "a date like 2024/01/09",
            "yyyy/mm/dd",
        ),
        (
            r"\d{1,2}/\d{1,2}/\d{2}",
            ["1/9/24", "01/09/24", "12/31/99", "7/4/26"],
            ["1/9/2024", "1-9-24", "13/40", "1/9"],
            "a short date with slashes and a two-digit year",
            "month/day/year with a two-digit year",
            "a short date like 1/9/24",
            "date with slashes",
        ),
    ]
    for regex, pos, neg, precise, medium, casual, extra in date_forms:
        _add(patterns, regex, pos, neg, _descriptions(precise, medium, casual, extra), "date")

    months = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December",
    ]
    short_months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    _add(
        patterns,
        r"(?:January|February|March|April|May|June|July|August|September|October|November|December) \d{1,2}, \d{4}",
        ["January 9, 2024", "December 31, 1999", "May 1, 2000", "July 4, 2026"],
        ["january 9, 2024", "Jan 9, 2024", "January 9 2024", "January 9, 24"],
        _descriptions(
            "a full month name, a day, a comma, and a four-digit year",
            "a date written like January 9, 2024",
            "a long date",
            "month day, year",
        ),
        "date",
    )
    _add(
        patterns,
        r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec) \d{1,2}, \d{4}",
        ["Jan 9, 2024", "Dec 31, 1999", "May 1, 2000", "Jul 4, 2026"],
        ["January 9, 2024", "jan 9, 2024", "Jan 9 2024", "Jan 9, 24"],
        _descriptions(
            "a three-letter month abbreviation, a day, a comma, and a four-digit year",
            "a date written like Jan 9, 2024",
            "a short month date",
            "abbreviated month date",
        ),
        "date",
    )

    # Times.
    time_forms = [
        (
            r"\d{2}:\d{2}",
            ["00:00", "09:05", "13:45", "23:59"],
            ["9:05", "09:5", "09-05", "24:00x", "0905"],
            "two digits, a colon, and two digits",
            "a 24-hour time with zero padding",
            "a time like 09:05",
            "hh:mm",
        ),
        (
            r"\d{2}:\d{2}:\d{2}",
            ["00:00:00", "09:05:07", "13:45:59", "23:59:59"],
            ["09:05", "9:05:07", "09:05:7", "09-05-07"],
            "hours, minutes, and seconds separated by colons, with zero padding",
            "a time with seconds",
            "a time like 09:05:07",
            "hh:mm:ss",
        ),
        (
            r"\d{1,2}:\d{2} ?(?:AM|PM)",
            ["9:05 AM", "09:05PM", "12:00 AM", "1:30 PM"],
            ["9:05", "9:05 am", "9:05 XM", "09:05:00 AM"],
            "a 12-hour time followed by AM or PM",
            "a clock time with AM or PM",
            "a time like 9:05 AM",
            "time with am or pm",
        ),
        (
            r"(?:[01]\d|2[0-3]):[0-5]\d",
            ["00:00", "09:05", "13:45", "23:59"],
            ["24:00", "09:60", "9:05", "23:5"],
            "a valid 24-hour time from 00:00 through 23:59",
            "a real clock time in 24-hour form",
            "a valid time",
            "hours and minutes that can actually occur",
        ),
    ]
    for regex, pos, neg, precise, medium, casual, extra in time_forms:
        _add(patterns, regex, pos, neg, _descriptions(precise, medium, casual, extra), "time")

    # Phone numbers.
    phone_forms = [
        (
            r"\d{3}-\d{3}-\d{4}",
            ["617-555-0142", "415-555-0199", "212-555-0100", "000-000-0000"],
            ["6175550142", "617-555-014", "617.555.0142", "(617) 555-0142"],
            "three digits, a hyphen, three digits, a hyphen, and four digits",
            "a US phone number with hyphens",
            "a phone number",
            "phone with dashes",
        ),
        (
            r"\(\d{3}\) \d{3}-\d{4}",
            ["(617) 555-0142", "(415) 555-0199", "(212) 555-0100", "(000) 000-0000"],
            ["617-555-0142", "(617)555-0142", "(617) 5550142", "617 555 0142"],
            "an area code in parentheses, a space, then three digits, a hyphen, and four digits",
            "a US phone number with parentheses",
            "a phone number like (617) 555-0142",
            "phone with area code",
        ),
        (
            r"\d{3}\.\d{3}\.\d{4}",
            ["617.555.0142", "415.555.0199", "212.555.0100", "000.000.0000"],
            ["617-555-0142", "617.555.014", "6175550142", "617.555.0142."],
            "three digits, a dot, three digits, a dot, and four digits",
            "a US phone number with dots",
            "a dotted phone number",
            "phone with periods",
        ),
        (
            r"\+1 \d{3} \d{3} \d{4}",
            ["+1 617 555 0142", "+1 415 555 0199", "+1 212 555 0100", "+1 000 000 0000"],
            ["617 555 0142", "+1-617-555-0142", "+1 617 555 014", "1 617 555 0142"],
            "plus sign, 1, then three groups of digits separated by spaces",
            "a US phone number with country code",
            "a phone number with +1",
            "international style US phone",
        ),
        (
            r"\d{3}-\d{4}",
            ["555-0142", "555-0199", "555-0100", "000-0000"],
            ["5550142", "555-014", "55-0142", "555 0142"],
            "three digits, a hyphen, and four digits",
            "a local phone number with a hyphen",
            "a short phone number",
            "seven digit phone",
        ),
    ]
    for regex, pos, neg, precise, medium, casual, extra in phone_forms:
        _add(patterns, regex, pos, neg, _descriptions(precise, medium, casual, extra), "phone")

    # Hex colours.
    _add(
        patterns,
        r"#[0-9A-Fa-f]{6}",
        ["#1a2b3c", "#FFFFFF", "#000000", "#aAbBcC"],
        ["1a2b3c", "#1a2b3", "#1a2b3c4", "#GGHHII", "#fff"],
        _descriptions(
            "a hash followed by exactly six hexadecimal digits",
            "a six-digit hex colour with a leading hash",
            "a hex colour",
            "html color code",
        ),
        "color",
    )
    _add(
        patterns,
        r"#[0-9A-Fa-f]{3}",
        ["#fff", "#1a2", "#ABC", "#0f0"],
        ["#ffff", "fff", "#ggg", "#12"],
        _descriptions(
            "a hash followed by exactly three hexadecimal digits",
            "a short hex colour with a leading hash",
            "a short hex colour",
            "three digit color code",
        ),
        "color",
    )
    _add(
        patterns,
        r"#(?:[0-9A-Fa-f]{6}|[0-9A-Fa-f]{3})",
        ["#fff", "#1a2b3c", "#ABC", "#FFFFFF"],
        ["fff", "#ffff", "#12", "#GGHHII"],
        _descriptions(
            "a hash followed by either three or six hexadecimal digits",
            "a hex colour in short or long form",
            "a hex colour",
            "css color",
        ),
        "color",
    )
    _add(
        patterns,
        r"[0-9A-Fa-f]{6}",
        ["1a2b3c", "FFFFFF", "000000", "aAbBcC"],
        ["#1a2b3c", "1a2b3", "1a2b3c4", "GGHHII"],
        _descriptions(
            "exactly six hexadecimal digits",
            "a six-digit hex colour without a hash",
            "six hex digits",
            "bare color code",
        ),
        "color",
    )

    # File extensions and file names.
    extensions = [
        "txt", "pdf", "png", "jpg", "jpeg", "gif", "csv", "json", "xml", "html",
        "css", "js", "py", "md", "zip", "tar", "gz", "doc", "docx", "xls",
        "xlsx", "ppt", "pptx", "svg", "webp", "mp3", "mp4", "wav", "mov", "avi",
    ]
    for ext in extensions:
        _add(
            patterns,
            rf"[A-Za-z0-9_-]+\.{ext}",
            [f"report.{ext}", f"file_1.{ext}", f"notes-final.{ext}", f"A.{ext}"],
            [f"report.{ext}x", f"report{ext}", f".{ext}", f"report.{ext.upper()}" if ext != ext.upper() else f"report.{ext} "],
            _descriptions(
                f"a file name ending with .{ext}",
                f"a file with the {ext} extension",
                f"a {ext} file",
                f"filename ending in {ext}",
            ),
            "file",
        )
    _add(
        patterns,
        r"[A-Za-z0-9_-]+\.[A-Za-z0-9]{1,5}",
        ["report.txt", "photo.JPG", "a.b", "notes_1.md"],
        ["report", "report.", ".txt", "report.toolong"],
        _descriptions(
            "a file name, a dot, and an extension of one to five letters or digits",
            "a file name with an extension",
            "a file name",
            "filename with extension",
        ),
        "file",
    )

    # Emails, URLs, domains, IPs.
    _add(
        patterns,
        r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        ["ada@example.com", "a.b@mail.co", "user_1@sub.example.org", "x@y.io"],
        ["ada.example.com", "ada@", "@example.com", "ada@example", "ada @example.com"],
        _descriptions(
            "an email address with a local part, an at sign, a domain, and a suffix",
            "an email address",
            "an email",
            "email",
        ),
        "email",
    )
    _add(
        patterns,
        r"https?://[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?:/[A-Za-z0-9._~:/?#\[\]@!$&'()*+,;=-]*)?",
        ["https://example.com", "http://example.com/path", "https://sub.example.org/a/b", "http://x.io"],
        ["example.com", "ftp://example.com", "https://example", "https:/example.com"],
        _descriptions(
            "an http or https URL with a domain name",
            "a web address starting with http or https",
            "a url",
            "website link",
        ),
        "url",
    )
    _add(
        patterns,
        r"(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,}",
        ["example.com", "sub.example.org", "x.io", "a.b.co"],
        ["example", "example.", ".com", "example.c", "http://example.com"],
        _descriptions(
            "a domain name with at least one dot and a letter suffix",
            "a domain name",
            "a website domain",
            "domain",
        ),
        "url",
    )
    _add(
        patterns,
        r"(?:\d{1,3}\.){3}\d{1,3}",
        ["192.168.0.1", "8.8.8.8", "0.0.0.0", "255.255.255.255"],
        ["192.168.0", "192.168.0.1.1", "192.168.0.a", "192,168,0,1"],
        _descriptions(
            "four groups of one to three digits separated by dots",
            "an IPv4 address",
            "an ip address",
            "ip",
        ),
        "ip",
    )
    _add(
        patterns,
        r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?:\.(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)){3}",
        ["192.168.0.1", "8.8.8.8", "0.0.0.0", "255.255.255.255"],
        ["256.0.0.1", "192.168.0", "192.168.0.1.1", "999.1.1.1"],
        _descriptions(
            "a valid IPv4 address with each part between 0 and 255",
            "an IPv4 address with values in range",
            "a real ip address",
            "ip address",
        ),
        "ip",
    )

    # Money, percentages, versions, numbers.
    _add(
        patterns,
        r"\$\d+(?:\.\d{2})?",
        ["$5", "$5.00", "$19.99", "$0.50"],
        ["5.00", "$5.0", "$5.000", "$.50", "$"],
        _descriptions(
            "a dollar sign followed by digits, optionally with a dot and two decimal digits",
            "a dollar amount",
            "a price",
            "money",
        ),
        "money",
    )
    _add(
        patterns,
        r"\$\d{1,3}(?:,\d{3})*(?:\.\d{2})?",
        ["$5", "$1,234", "$1,234.56", "$12.00"],
        ["$1234.5", "1,234", "$1,23", "$1,234.567"],
        _descriptions(
            "a dollar amount with optional thousands separators and optional cents",
            "a dollar amount with commas",
            "a price with commas",
            "formatted money",
        ),
        "money",
    )
    _add(
        patterns,
        r"\d+(?:\.\d+)?%",
        ["5%", "5.5%", "100%", "0.25%"],
        ["5", "%5", "5 %", "5.5"],
        _descriptions(
            "a number followed by a percent sign",
            "a percentage",
            "a percent",
            "percent value",
        ),
        "percent",
    )
    _add(
        patterns,
        r"\d+\.\d+\.\d+",
        ["1.0.0", "2.11.0", "0.1.12", "10.2.3"],
        ["1.0", "1.0.0.0", "v1.0.0", "1.0."],
        _descriptions(
            "three numbers separated by dots",
            "a version number with three parts",
            "a version number",
            "semver",
        ),
        "version",
    )
    _add(
        patterns,
        r"v?\d+\.\d+(?:\.\d+)?",
        ["1.0", "v1.0.0", "2.11", "v0.1.12"],
        ["1", "v", "1.0.0.0", "version 1.0"],
        _descriptions(
            "an optional v, then a version number with two or three parts",
            "a version number, optionally starting with v",
            "a version",
            "version string",
        ),
        "version",
    )
    _add(
        patterns,
        r"-?\d+",
        ["0", "42", "-7", "1000"],
        ["4.2", "42a", "--7", "", "+3"],
        _descriptions(
            "an optional minus sign followed by one or more digits",
            "a whole number, possibly negative",
            "an integer",
            "whole number",
        ),
        "number",
    )
    _add(
        patterns,
        r"-?\d+\.\d+",
        ["0.5", "42.0", "-7.25", "1000.01"],
        ["42", ".5", "42.", "4.2.1"],
        _descriptions(
            "an optional minus sign, digits, a dot, and more digits",
            "a decimal number",
            "a number with a decimal point",
            "decimal",
        ),
        "number",
    )
    _add(
        patterns,
        r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?",
        ["1", "1.5", "-2.0e10", "3E-4"],
        ["e10", "1.2.3", "", "1e"],
        _descriptions(
            "a number, optionally with a decimal part and scientific notation",
            "a number in ordinary or scientific form",
            "a number",
            "numeric value",
        ),
        "number",
    )

    # MAC, UUID, hashes, binary.
    _add(
        patterns,
        r"(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}",
        ["00:1A:2B:3C:4D:5E", "ff:ff:ff:ff:ff:ff", "01:23:45:67:89:ab", "AA:BB:CC:DD:EE:FF"],
        ["00:1A:2B:3C:4D", "001A2B3C4D5E", "00-1A-2B-3C-4D-5E", "00:1A:2B:3C:4D:5G"],
        _descriptions(
            "six pairs of hexadecimal digits separated by colons",
            "a MAC address with colons",
            "a mac address",
            "hardware address",
        ),
        "mac",
    )
    _add(
        patterns,
        r"(?:[0-9A-Fa-f]{2}-){5}[0-9A-Fa-f]{2}",
        ["00-1A-2B-3C-4D-5E", "ff-ff-ff-ff-ff-ff", "01-23-45-67-89-ab", "AA-BB-CC-DD-EE-FF"],
        ["00:1A:2B:3C:4D:5E", "00-1A-2B-3C-4D", "001A2B3C4D5E", "00-1A-2B-3C-4D-5G"],
        _descriptions(
            "six pairs of hexadecimal digits separated by hyphens",
            "a MAC address with hyphens",
            "a hyphenated mac address",
            "mac address with dashes",
        ),
        "mac",
    )
    _add(
        patterns,
        r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}",
        [
            "123e4567-e89b-12d3-a456-426614174000",
            "00000000-0000-0000-0000-000000000000",
            "AAAAAAAA-BBBB-CCCC-DDDD-EEEEEEEEEEEE",
            "abcdef01-2345-6789-abcd-ef0123456789",
        ],
        [
            "123e4567e89b12d3a456426614174000",
            "123e4567-e89b-12d3-a456-42661417400",
            "123e4567-e89b-12d3-a456-4266141740000",
            "not-a-uuid",
        ],
        _descriptions(
            "a UUID with five hyphen-separated hexadecimal groups",
            "a UUID",
            "a uuid",
            "guid",
        ),
        "uuid",
    )
    _add(
        patterns,
        r"[0-9a-f]{32}",
        ["d41d8cd98f00b204e9800998ecf8427e", "0" * 32, "a" * 32, "0123456789abcdef0123456789abcdef"],
        ["D41D8CD98F00B204E9800998ECF8427E", "abc", "g" * 32, "0" * 31],
        _descriptions(
            "exactly 32 lowercase hexadecimal digits",
            "an MD5-style hex digest",
            "a 32 character hash",
            "md5 hash",
        ),
        "hash",
    )
    _add(
        patterns,
        r"[01]+",
        ["0", "1", "0101", "11110000"],
        ["012", "10a", "", "0 1"],
        _descriptions(
            "one or more binary digits",
            "a binary string",
            "bits",
            "binary number",
        ),
        "binary",
    )
    _add(
        patterns,
        r"[0-9A-Fa-f]+",
        ["0", "ff", "1A2b", "DEADBEEF"],
        ["xyz", "", "12 34", "0xFF"],
        _descriptions(
            "one or more hexadecimal digits",
            "a hexadecimal string",
            "hex digits",
            "hex number",
        ),
        "hex",
    )

    # Social and identifier forms.
    _add(
        patterns,
        r"#[A-Za-z0-9_]+",
        ["#demo", "#Hello_1", "#a", "#regex_demo"],
        ["demo", "#", "#has space", "#bad-tag"],
        _descriptions(
            "a hash followed by letters, digits, or underscores",
            "a hashtag",
            "a tag",
            "hashtag",
        ),
        "social",
    )
    _add(
        patterns,
        r"@[A-Za-z0-9_]{1,15}",
        ["@ada", "@user_1", "@A", "@regexdemo"],
        ["ada", "@", "@thisnameiswaytoolong", "@bad-name"],
        _descriptions(
            "an at sign followed by 1 to 15 letters, digits, or underscores",
            "a social media handle",
            "a username",
            "handle",
        ),
        "social",
    )
    _add(
        patterns,
        r"[A-Za-z][A-Za-z0-9_]{2,15}",
        ["ada", "user_1", "RegexDemo", "abc"],
        ["1abc", "ab", "has space", "this_name_is_much_too_long"],
        _descriptions(
            "a letter followed by 2 to 15 letters, digits, or underscores",
            "a simple username",
            "a username",
            "login name",
        ),
        "social",
    )
    _add(
        patterns,
        r"[A-Z]{2}\d{6}",
        ["AB123456", "ZZ000000", "XY987654", "QQ111111"],
        ["A123456", "AB12345", "ab123456", "AB1234567"],
        _descriptions(
            "two uppercase letters followed by six digits",
            "an identifier with two letters and six digits",
            "a letter-digit code",
            "id code",
        ),
        "id",
    )
    _add(
        patterns,
        r"[A-Z]{3}-\d{4}",
        ["ABC-1234", "ZZZ-0000", "XYZ-9876", "QQQ-1111"],
        ["AB-1234", "ABC1234", "abc-1234", "ABC-123"],
        _descriptions(
            "three uppercase letters, a hyphen, and four digits",
            "a code with three letters and four digits",
            "a product code",
            "sku",
        ),
        "id",
    )

    # Parameterized families to reach about 1,300 distinct patterns.
    prefixes = [
        "ID", "SKU", "ORD", "INV", "USR", "REF", "ACC", "TKT", "BOX", "LOT",
        "BIN", "TAG", "KEY", "PIN", "JOB", "RUN", "DOC", "IMG", "VID", "AUD",
    ]
    separators = ["-", "_", ""]
    for prefix in prefixes:
        for sep in separators:
            for width in range(3, 9):
                regex = rf"{prefix}{sep}\d{{{width}}}"
                body = "7" * width
                short = "7" * (width - 1)
                long = "7" * (width + 1)
                positives = [f"{prefix}{sep}{body}", f"{prefix}{sep}{'0' * width}", f"{prefix}{sep}{'1' * width}", f"{prefix}{sep}{'9' * width}"]
                negatives = [f"{prefix}{sep}{short}", f"{prefix}{sep}{long}", f"{prefix.lower()}{sep}{body}", f"{prefix}{sep}{'a' * width}"]
                if sep:
                    negatives.append(f"{prefix}{body}")
                else:
                    negatives.append(f"{prefix}-{body}")
                shown = f"{prefix}{sep}{body}"
                _add(
                    patterns,
                    regex,
                    positives,
                    negatives,
                    _descriptions(
                        f"the prefix {prefix}, {('a ' + ('hyphen' if sep == '-' else 'underscore') + ', ') if sep else ''}then exactly {width} digits",
                        f"an identifier starting with {prefix} and ending with {width} digits",
                        f"a {prefix} code",
                        f"code like {shown}",
                    ),
                    "id",
                )

    # Letter codes with varying lengths.
    for letters in range(2, 7):
        for digits in range(2, 7):
            for sep in ["-", ""]:
                regex = rf"[A-Z]{{{letters}}}{sep}\d{{{digits}}}"
                left = "A" * letters
                right = "4" * digits
                positives = [f"{left}{sep}{right}", f"{'B' * letters}{sep}{'0' * digits}", f"{'Z' * letters}{sep}{'9' * digits}", f"{'Q' * letters}{sep}{'1' * digits}"]
                negatives = [
                    f"{left.lower()}{sep}{right}",
                    f"{'A' * (letters - 1)}{sep}{right}" if letters > 1 else f"{right}",
                    f"{left}{sep}{'4' * (digits - 1)}",
                    f"{left}{sep}{'4' * (digits + 1)}",
                ]
                _add(
                    patterns,
                    regex,
                    positives,
                    negatives,
                    _descriptions(
                        f"exactly {letters} uppercase letters, {('a hyphen, ' if sep else '')}then exactly {digits} digits",
                        f"a code with {letters} capital letters and {digits} digits",
                        f"a {letters}-letter code",
                        f"code like {left}{sep}{right}",
                    ),
                    "id",
                )

    # Fixed-length digit strings and alphanumeric tokens.
    for width in range(2, 13):
        regex = rf"\d{{{width}}}"
        positives = ["0" * width, "1" * width, "9" * width, ("1234567890" * 2)[:width]]
        negatives = ["0" * (width - 1) if width > 1 else "", "0" * (width + 1), "a" * width, "1" * width + "x"]
        _add(
            patterns,
            regex,
            positives,
            negatives,
            _descriptions(
                f"exactly {width} digits",
                f"a string of {width} digits and nothing else",
                f"a {width}-digit number",
                f"{width} digits",
            ),
            "number",
        )
        regex = rf"[A-Za-z0-9]{{{width}}}"
        positives = ["a" * width, "Z" * width, "1" * width, ("ab12" * 4)[:width]]
        negatives = ["a" * (width - 1) if width > 1 else "", "a" * (width + 1), "a" * (width - 1) + "-", "a" * width + " "]
        _add(
            patterns,
            regex,
            positives,
            negatives,
            _descriptions(
                f"exactly {width} letters or digits",
                f"an alphanumeric string of length {width}",
                f"a {width}-character code",
                f"{width} letters or numbers",
            ),
            "id",
        )
        regex = rf"[A-Z]{{{width}}}"
        positives = ["A" * width, "Z" * width, "Q" * width, ("ABCXYZ" * 3)[:width]]
        negatives = ["a" * width, "A" * (width - 1) if width > 1 else "", "A" * (width + 1), "A" * (width - 1) + "1"]
        _add(
            patterns,
            regex,
            positives,
            negatives,
            _descriptions(
                f"exactly {width} uppercase letters",
                f"a string of {width} capital letters",
                f"{width} capital letters",
                f"uppercase word of length {width}",
            ),
            "text",
        )
        regex = rf"[a-z]{{{width}}}"
        positives = ["a" * width, "z" * width, "q" * width, ("abcxyz" * 3)[:width]]
        negatives = ["A" * width, "a" * (width - 1) if width > 1 else "", "a" * (width + 1), "a" * (width - 1) + "1"]
        _add(
            patterns,
            regex,
            positives,
            negatives,
            _descriptions(
                f"exactly {width} lowercase letters",
                f"a string of {width} small letters",
                f"{width} lowercase letters",
                f"lowercase word of length {width}",
            ),
            "text",
        )

    # Units and measurements.
    units = [
        ("kg", "kilograms"),
        ("g", "grams"),
        ("lb", "pounds"),
        ("oz", "ounces"),
        ("km", "kilometres"),
        ("m", "metres"),
        ("cm", "centimetres"),
        ("mm", "millimetres"),
        ("mi", "miles"),
        ("ft", "feet"),
        ("in", "inches"),
        ("mph", "miles per hour"),
        ("kph", "kilometres per hour"),
        ("C", "degrees Celsius"),
        ("F", "degrees Fahrenheit"),
        ("px", "pixels"),
        ("em", "em units"),
        ("ms", "milliseconds"),
        ("s", "seconds"),
        ("min", "minutes"),
    ]
    for unit, name in units:
        regex = rf"-?\d+(?:\.\d+)? ?{unit}"
        positives = [f"12{unit}", f"12 {unit}", f"3.5{unit}", f"-1.25 {unit}"]
        negatives = [f"12", f"{unit}", f"12{unit}x", f"12 {unit.upper()}" if unit != unit.upper() else f"12 {unit} "]
        _add(
            patterns,
            regex,
            positives,
            negatives,
            _descriptions(
                f"a number, optional space, then the unit {unit}",
                f"a measurement in {name}",
                f"a {name} amount",
                f"number with {unit}",
            ),
            "unit",
        )

    # Currency symbols and codes.
    currencies = [
        ("€", "euro"),
        ("£", "pound"),
        ("¥", "yen"),
        ("USD", "US dollars"),
        ("EUR", "euros"),
        ("GBP", "pounds sterling"),
        ("CAD", "Canadian dollars"),
        ("AUD", "Australian dollars"),
        ("JPY", "yen"),
        ("CHF", "Swiss francs"),
    ]
    for symbol, name in currencies:
        if symbol.isalpha():
            regex = rf"{symbol} ?\d+(?:\.\d{{2}})?"
            positives = [f"{symbol} 12", f"{symbol}12.50", f"{symbol} 0.99", f"{symbol}100"]
            negatives = [f"12 {symbol}", f"{symbol}", f"{symbol} 12.5", f"{symbol.lower()} 12"]
        else:
            regex = rf"{symbol}\d+(?:\.\d{{2}})?"
            positives = [f"{symbol}12", f"{symbol}12.50", f"{symbol}0.99", f"{symbol}100"]
            negatives = [f"12{symbol}", f"{symbol}", f"{symbol}12.5", f"{symbol}12.500"]
        _add(
            patterns,
            regex,
            positives,
            negatives,
            _descriptions(
                f"an amount in {name}",
                f"a {name} amount",
                f"a price in {name}",
                f"{name} value",
            ),
            "money",
        )

    # Weekdays, months, booleans, yes/no.
    _add(
        patterns,
        r"(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)",
        ["Monday", "Friday", "Sunday", "Wednesday"],
        ["monday", "Mon", "Funday", "Monday "],
        _descriptions("a full weekday name with a capital letter", "a day of the week", "a weekday", "day name"),
        "date",
    )
    _add(
        patterns,
        r"(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun)",
        ["Mon", "Fri", "Sun", "Wed"],
        ["Monday", "mon", "Tue.", "Thu "],
        _descriptions("a three-letter weekday abbreviation", "a short weekday name", "a short weekday", "weekday abbreviation"),
        "date",
    )
    _add(
        patterns,
        r"(?:yes|no|Yes|No|YES|NO)",
        ["yes", "no", "Yes", "NO"],
        ["y", "n", "yeah", "nope"],
        _descriptions("the word yes or no, in any common capitalization", "a yes or no answer", "yes or no", "yes/no"),
        "text",
    )
    _add(
        patterns,
        r"(?:true|false|True|False|TRUE|FALSE)",
        ["true", "false", "True", "FALSE"],
        ["t", "yes", "truth", "False "],
        _descriptions("the word true or false, in any common capitalization", "a boolean word", "true or false", "boolean"),
        "text",
    )

    # Coordinates, ports, status codes, MIME types.
    _add(
        patterns,
        r"-?\d{1,3}\.\d+,-?\d{1,3}\.\d+",
        ["42.3601,-71.0589", "-33.8688,151.2093", "0.0,0.0", "51.5074,-0.1278"],
        ["42.3601, -71.0589", "42,-71", "42.3601;-71.0589", "lat,lon"],
        _descriptions(
            "two decimal numbers separated by a comma",
            "a latitude and longitude pair",
            "coordinates",
            "lat lon",
        ),
        "geo",
    )
    _add(
        patterns,
        r"\d{1,5}",
        ["80", "443", "8080", "65535"],
        ["", "12a", "1.5", "-1"],
        _descriptions(
            "one to five digits",
            "a port number written as digits",
            "a port",
            "port number",
        ),
        "network",
    )
    _add(
        patterns,
        r"[1-5]\d{2}",
        ["200", "404", "301", "500"],
        ["99", "600", "20", "2000"],
        _descriptions(
            "a three-digit status code starting with 1 through 5",
            "an HTTP status code",
            "a status code",
            "http code",
        ),
        "network",
    )
    mimes = [
        "text/plain", "text/html", "text/css", "application/json", "application/xml",
        "application/pdf", "application/zip", "image/png", "image/jpeg", "image/gif",
        "image/svg+xml", "audio/mpeg", "video/mp4", "multipart/form-data",
    ]
    for mime in mimes:
        escaped = mime.replace("+", r"\+")
        _add(
            patterns,
            escaped,
            [mime, mime, mime, mime],
            [mime.upper(), mime.replace("/", "-"), mime + " ", mime.split("/")[0]],
            _descriptions(
                f"the MIME type {mime}",
                f"the content type {mime}",
                f"a {mime} type",
                mime,
            ),
            "mime",
        )

    # Paths and slugs.
    _add(
        patterns,
        r"/[A-Za-z0-9_./-]+",
        ["/tmp/report.txt", "/home/ada", "/a", "/var/log/app.log"],
        ["tmp/report.txt", "/", "/has space", "C:\\tmp"],
        _descriptions(
            "an absolute Unix path starting with a slash",
            "a Unix file path",
            "a file path",
            "linux path",
        ),
        "path",
    )
    _add(
        patterns,
        r"[A-Za-z]:\\[A-Za-z0-9_ .\\-]+",
        [r"C:\Users\Ada", r"D:\data\file.txt", r"C:\temp", r"E:\notes"],
        [r"C:/Users/Ada", r"\Users\Ada", r"C:\Users\Ada?", "Users"],
        _descriptions(
            "a Windows path starting with a drive letter",
            "a Windows file path",
            "a Windows path",
            "windows file path",
        ),
        "path",
    )
    _add(
        patterns,
        r"[a-z0-9]+(?:-[a-z0-9]+)*",
        ["hello-world", "regex", "a-b-c", "demo-2024"],
        ["Hello-World", "hello_world", "-hello", "hello-"],
        _descriptions(
            "lowercase words separated by hyphens",
            "a URL slug",
            "a slug",
            "hyphenated name",
        ),
        "text",
    )
    _add(
        patterns,
        r"[a-z0-9]+(?:_[a-z0-9]+)*",
        ["hello_world", "regex", "a_b_c", "demo_2024"],
        ["Hello_World", "hello-world", "_hello", "hello_"],
        _descriptions(
            "lowercase words separated by underscores",
            "a snake_case name",
            "a snake case name",
            "underscore name",
        ),
        "text",
    )

    # Quoted strings and simple tokens.
    _add(
        patterns,
        r'"[^"]*"',
        ['""', '"hello"', '"a b"', '"say hi"'],
        ["hello", '"hello', "hello\"", "'hello'"],
        _descriptions(
            "text enclosed in double quotes",
            "a double-quoted string",
            "quoted text",
            "string in quotes",
        ),
        "text",
    )
    _add(
        patterns,
        r"'[^']*'",
        ["''", "'hello'", "'a b'", "'say hi'"],
        ["hello", "'hello", "hello'", '"hello"'],
        _descriptions(
            "text enclosed in single quotes",
            "a single-quoted string",
            "quoted text",
            "string in single quotes",
        ),
        "text",
    )

    # Credit-card-like digit groups, synthetic only.
    _add(
        patterns,
        r"\d{4} \d{4} \d{4} \d{4}",
        ["1234 5678 9012 3456", "0000 0000 0000 0000", "9999 8888 7777 6666", "4111 1111 1111 1111"],
        ["1234567890123456", "1234-5678-9012-3456", "1234 5678 9012", "1234 5678 9012 345"],
        _descriptions(
            "four groups of four digits separated by spaces",
            "a card-style number with spaces",
            "a card number",
            "sixteen digits in groups",
        ),
        "number",
    )
    _add(
        patterns,
        r"\d{4}-\d{4}-\d{4}-\d{4}",
        ["1234-5678-9012-3456", "0000-0000-0000-0000", "9999-8888-7777-6666", "4111-1111-1111-1111"],
        ["1234 5678 9012 3456", "1234567890123456", "1234-5678-9012", "1234-5678-9012-345"],
        _descriptions(
            "four groups of four digits separated by hyphens",
            "a card-style number with hyphens",
            "a dashed card number",
            "sixteen digits with dashes",
        ),
        "number",
    )

    # ISBN-like and tracking-like codes.
    _add(
        patterns,
        r"\d{3}-\d-\d{5}-\d{3}-\d",
        ["978-0-12345-678-9", "978-1-23456-789-0", "123-4-56789-012-3", "000-0-00000-000-0"],
        ["9780123456789", "978-0-12345-678", "978-0-12345-678-90", "978 0 12345 678 9"],
        _descriptions(
            "an ISBN-13 style number with hyphens",
            "an ISBN with hyphens",
            "an isbn",
            "book number",
        ),
        "id",
    )
    _add(
        patterns,
        r"1Z[0-9A-Z]{16}",
        ["1Z999AA10123456784", "1Z0000000000000000", "1ZABCDEF1234567890", "1Z1111111111111111"],
        ["1Z999AA1012345678", "999AA10123456784", "1z999AA10123456784", "1Z999AA101234567845"],
        _descriptions(
            "1Z followed by 16 uppercase letters or digits",
            "a tracking-style code starting with 1Z",
            "a tracking number",
            "shipping code",
        ),
        "id",
    )

    # Country and language codes.
    _add(
        patterns,
        r"[A-Z]{2}",
        ["US", "GB", "FR", "JP"],
        ["us", "USA", "U", "U1"],
        _descriptions("exactly two uppercase letters", "a two-letter country code", "a country code", "country abbreviation"),
        "code",
    )
    _add(
        patterns,
        r"[a-z]{2}",
        ["en", "fr", "de", "ja"],
        ["EN", "eng", "e", "e1"],
        _descriptions("exactly two lowercase letters", "a two-letter language code", "a language code", "language abbreviation"),
        "code",
    )
    _add(
        patterns,
        r"[a-z]{2}-[A-Z]{2}",
        ["en-US", "fr-FR", "de-DE", "pt-BR"],
        ["en_US", "EN-US", "en-us", "eng-US"],
        _descriptions(
            "a lowercase language code, a hyphen, and an uppercase region code",
            "a language and region code",
            "a locale code",
            "locale",
        ),
        "code",
    )

    # Repeated literal phrases with small variations.
    words = ["cat", "dog", "bird", "fish", "tree", "book", "lamp", "desk", "chair", "phone"]
    for word in words:
        _add(
            patterns,
            rf"{word}(?: {word})+",
            [f"{word} {word}", f"{word} {word} {word}", f"{word} {word} {word} {word}", f"{word} {word} {word} {word} {word}"],
            [word, f"{word}{word}", f"{word}  {word}", f"{word} {word} "],
            _descriptions(
                f"the word {word} repeated, separated by spaces, at least twice",
                f"the word {word} more than once",
                f"repeated {word}",
                f"{word} again",
            ),
            "text",
        )
        _add(
            patterns,
            rf".*\b{word}\b.*",
            [word, f"a {word}", f"{word} here", f"see the {word} now"],
            [f"{word}s", f"x{word}", "nothing", f"{word}ish"],
            _descriptions(
                f"a line that contains the word {word}",
                f"text containing {word}",
                f"mentions {word}",
                f"has {word}",
            ),
            "text",
        )

    # Colour names and simple enumerations with prefixes.
    colours = ["red", "green", "blue", "black", "white", "yellow", "orange", "purple", "pink", "brown", "gray", "grey"]
    for colour in colours:
        _add(
            patterns,
            colour,
            [colour, colour, colour, colour],
            [colour.upper(), colour + "s", " " + colour, colour[:-1]],
            _descriptions(
                f"exactly the word {colour}",
                f"the colour {colour}",
                colour,
                f"just {colour}",
            ),
            "color",
        )

    # More date variants with month numbers and day numbers.
    for sep in ["-", "/", "."]:
        for year_first in [True, False]:
            if year_first:
                regex = rf"\d{{4}}{sep}\d{{1,2}}{sep}\d{{1,2}}"
                positives = [f"2024{sep}1{sep}9", f"2024{sep}01{sep}09", f"1999{sep}12{sep}31", f"2000{sep}2{sep}29"]
                negatives = [f"24{sep}1{sep}9", f"2024{sep}1", f"2024 {sep} 1 {sep} 9", f"2024{sep}1{sep}9{sep}0"]
                precise = f"a four-digit year, then month and day, separated by {sep}"
            else:
                regex = rf"\d{{1,2}}{sep}\d{{1,2}}{sep}\d{{4}}"
                positives = [f"1{sep}9{sep}2024", f"01{sep}09{sep}2024", f"12{sep}31{sep}1999", f"2{sep}29{sep}2000"]
                negatives = [f"1{sep}9{sep}24", f"1{sep}9", f"1 {sep} 9 {sep} 2024", f"1{sep}9{sep}2024{sep}0"]
                precise = f"month and day, then a four-digit year, separated by {sep}"
            _add(
                patterns,
                regex,
                positives,
                negatives,
                _descriptions(precise, "a numeric date", "a date", f"date with {sep}"),
                "date",
            )

    # Deduplicate by regex, keep first occurrence.
    unique = []
    seen = set()
    for item in patterns:
        if item["regex"] in seen:
            continue
        seen.add(item["regex"])
        unique.append(item)

    # Optional filler: prefixed hex tokens, at most `filler` of them.
    target = len(unique) + filler
    extra_index = 0
    while len(unique) < target:
        width = 4 + (extra_index % 8)
        prefix = "H" + str(extra_index)
        regex = rf"{prefix}[0-9A-F]{{{width}}}"
        if regex not in seen:
            body = "A" * width
            unique.append(
                {
                    "regex": regex,
                    "positives": [prefix + body, prefix + "0" * width, prefix + "F" * width, prefix + ("A1" * 8)[:width]],
                    "negatives": [prefix + "a" * width, prefix + "A" * (width - 1), prefix + "A" * (width + 1), prefix + "G" * width],
                    "descriptions": _descriptions(
                        f"the prefix {prefix} followed by exactly {width} uppercase hexadecimal digits",
                        f"a hex token starting with {prefix}",
                        f"a {prefix} hex code",
                        f"code starting with {prefix}",
                    ),
                    "category": "hex",
                }
            )
            seen.add(regex)
        extra_index += 1
        if extra_index > 5000:
            break

    rng.shuffle(unique)
    return unique


def everyday_examples(seed=13, filler=0):
    patterns = build_everyday(seed, filler=filler)
    examples = []
    for index, pattern in enumerate(patterns):
        pattern_id = f"everyday-{index:04d}"
        descriptions = list(pattern["descriptions"])
        # Keep 3 or 4 descriptions, varying the count a little.
        if index % 2 == 0 and len(descriptions) > 3:
            descriptions = descriptions[:3]
        for desc_index, description in enumerate(descriptions):
            examples.append(
                {
                    "id": f"{pattern_id}-{desc_index}",
                    "group_id": pattern_id,
                    "source": "everyday",
                    "category": pattern["category"],
                    "description": description,
                    "regex": pattern["regex"],
                    "positives": pattern["positives"],
                    "negatives": pattern["negatives"],
                }
            )
    return examples
