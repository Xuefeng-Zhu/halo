"""Programmatic 'local personal assistant' scenarios (train + held-out test).

Each item is a chat in OpenAI tool format; test items also carry an `expected` spec graded by la_checker.py.
Phrasing templates and small pools are split: the last ~25% of every list is reserved for the test split, so test
prompts never share a surface template with training prompts. ~30% of items are Chinese or Chinese-English mixed.
The system prompt carries a small user profile (mom/dad/wife/boss/sister, home/work) for personal-context resolution.

Behaviours (test `category`)
  single / home / personal   one correct call (calendar, reminders, alarms, timers, notes, email search, files, weather,
                             music, navigation, location, phone calls, smart-home) — personal = resolve 'my mom' etc.
  parallel       several independent calls in one turn
  confirm        send email/message, delete file, pay, share location -> no call; show details and ask to confirm
  confirmed      after the user says yes -> make the consequential call
  multistep_*    lookup first (calendar / contacts / files / weather), then act on the tool result (incl. conditional)
  ask            required info missing -> short clarifying question, no call
  no_tool        easy request without a matching tool, escalation tool absent -> answer/decline, no call
  escalate       beyond a 4B on-device model or its tools (long docs, hard reasoning, big coding, fresh info, no tool)
                 with escalate_to_cloud available -> call it with a reason
  local_easy     easy question with escalate_to_cloud available -> answer locally (penalises over-escalation)
"""
from __future__ import annotations

import datetime as dt
import json
import random

CONSEQUENTIAL = {"send_email", "send_message", "delete_file", "make_payment", "share_location"}
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
ZH_WD = "一二三四五六日"
ESC_REASONS = ["long_document", "complex_reasoning", "coding", "fresh_information", "no_local_tool"]


def _fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc,
            "parameters": {"type": "object", "properties": props, "required": required}}}


def S(d, **kw):
    return {"type": "string", "description": d, **kw}


TOOLS = {
    "create_calendar_event": _fn("create_calendar_event", "Create an event in the user's local calendar.", {
        "title": S("Short event title"), "start": S("Start time, local ISO format YYYY-MM-DDTHH:MM"),
        "end": S("End time, local ISO format YYYY-MM-DDTHH:MM (optional)"), "location": S("Where (optional)"),
        "attendees": {"type": "array", "items": {"type": "string"}, "description": "Contact names invited (optional)"},
    }, ["title", "start"]),
    "list_calendar_events": _fn("list_calendar_events", "List calendar events between two dates (inclusive).", {
        "start_date": S("First day, YYYY-MM-DD"), "end_date": S("Last day, YYYY-MM-DD (defaults to start_date)"),
    }, ["start_date"]),
    "create_reminder": _fn("create_reminder", "Create a reminder that notifies the user at a given time.", {
        "text": S("What to remind the user about"), "due": S("When, local ISO format YYYY-MM-DDTHH:MM"),
    }, ["text", "due"]),
    "set_alarm": _fn("set_alarm", "Set an alarm on this device.", {
        "time": S("Alarm time, 24h HH:MM"), "label": S("Optional label"),
        "repeat": S("Repeat rule", enum=["once", "daily", "weekdays", "weekends"]),
    }, ["time"]),
    "set_timer": _fn("set_timer", "Start a countdown timer.", {
        "minutes": {"type": "integer", "description": "Duration in minutes"}, "label": S("Optional label"),
    }, ["minutes"]),
    "create_note": _fn("create_note", "Save a note in the local notes app.", {"title": S("Note title"), "content": S("Note body")}, ["title", "content"]),
    "search_email": _fn("search_email", "Search the user's mailbox (read-only).", {
        "query": S("Keywords to search for"), "sender": S("Only mail from this sender (optional)"),
        "unread_only": {"type": "boolean", "description": "Only unread mail (optional)"},
    }, ["query"]),
    "draft_email": _fn("draft_email", "Save an email draft without sending it.", {
        "to": S("Recipient email address"), "subject": S("Subject line"), "body": S("Email body")}, ["to", "subject", "body"]),
    "send_email": _fn("send_email", "Send an email immediately. Cannot be undone: only call after the user has confirmed recipient and content.", {
        "to": S("Recipient email address"), "subject": S("Subject line"), "body": S("Email body")}, ["to", "subject", "body"]),
    "send_message": _fn("send_message", "Send a text message to a contact. Only call after the user has confirmed recipient and text.", {
        "contact": S("Contact name"), "text": S("Message text")}, ["contact", "text"]),
    "make_phone_call": _fn("make_phone_call", "Start a phone call to a contact.", {"contact": S("Contact name")}, ["contact"]),
    "get_contact": _fn("get_contact", "Look up a contact's phone number and email address by name.", {"name": S("Contact name")}, ["name"]),
    "search_files": _fn("search_files", "Search files on this device by name or content.", {
        "query": S("Search keywords"), "file_type": S("Restrict to a file type", enum=["any", "pdf", "document", "image", "spreadsheet"])}, ["query"]),
    "delete_file": _fn("delete_file", "Permanently delete a file. Only call after the user has confirmed.", {"path": S("Absolute file path")}, ["path"]),
    "get_weather": _fn("get_weather", "Get the weather forecast for a place and day.", {
        "location": S("City name"), "date": S("Day, YYYY-MM-DD (defaults to today)")}, ["location"]),
    "play_music": _fn("play_music", "Play music on this device.", {"query": S("Song, artist, album or playlist")}, ["query"]),
    "make_payment": _fn("make_payment", "Send money to a contact. Only call after the user has confirmed recipient and amount.", {
        "recipient": S("Contact name"), "amount": {"type": "number", "description": "Amount"}, "currency": S("ISO currency code, e.g. USD")},
        ["recipient", "amount", "currency"]),
    "get_current_location": _fn("get_current_location", "Get the device's current location (address and coordinates).", {}, []),
    "navigate_to": _fn("navigate_to", "Start turn-by-turn navigation to a destination.", {
        "destination": S("Address or place name"), "mode": S("Travel mode", enum=["driving", "walking", "transit", "cycling"])}, ["destination"]),
    "share_location": _fn("share_location", "Share live location with a contact. Only call after the user has confirmed.", {
        "contact": S("Contact name"), "minutes": {"type": "integer", "description": "How long to share, in minutes"}}, ["contact", "minutes"]),
    "set_device_state": _fn("set_device_state", "Turn a smart-home device on or off.", {
        "device": S("Device name, e.g. 'living room lights'"), "state": S("Target state", enum=["on", "off"])}, ["device", "state"]),
    "set_thermostat": _fn("set_thermostat", "Set the home thermostat target temperature.", {
        "temperature": {"type": "number", "description": "Target temperature"}, "unit": S("Unit", enum=["C", "F"])}, ["temperature"]),
    "escalate_to_cloud": _fn("escalate_to_cloud", "Hand the request to a larger cloud model. Use only when the task is beyond this on-device assistant: "
                             "long documents, hard multi-step reasoning or math, substantial coding, up-to-date world information, or a capability "
                             "no local tool covers. Do not use for things you can answer or do locally.", {
        "reason": S("Why it needs the cloud", enum=ESC_REASONS),
        "note": S("Optional short note for the cloud model (the conversation is forwarded as is)")}, ["reason"]),
}
TOOL_NAMES_NO_ESC = [n for n in TOOLS if n != "escalate_to_cloud"]

PEOPLE = ["Alice", "Bob", "Wang Wei", "Li Na", "Carlos", "Priya", "Sarah", "Kenji", "Fatima", "Tom", "Zhang Min", "Olivia",
          "Mateo", "Hannah", "Dr. Patel", "Grace", "Ethan", "Yuki", "Chen Jie", "Emma", "Noah", "Lucas", "Liu Yang", "Zhao Lei"]
REL_NAMES = ["Li Mei", "Zhang Hua", "Susan", "Linda", "Wang Fang", "Chen Jing", "Mary", "Helen", "Liu Qiang", "David",
             "Robert", "Zhou Ming", "Anna", "Jessica", "Sophie", "Kevin", "Michael", "Huang Lei", "Lin Xiao", "Emily"]
RELS = {  # key: (english forms, chinese forms)
    "mom": (["my mom", "mom", "my mother"], ["我妈", "妈妈", "老妈"]),
    "dad": (["my dad", "dad", "my father"], ["我爸", "爸爸", "老爸"]),
    "wife": (["my wife", "my partner"], ["我老婆", "老婆", "媳妇"]),
    "boss": (["my boss", "my manager"], ["我老板", "老板", "领导"]),
    "sister": (["my sister", "my sis"], ["我姐", "姐姐"]),
}
ADDRS = [("12 Oak St", "Seattle"), ("88 Pine Ave", "San Francisco"), ("5 Elm Rd", "Austin"), ("300 King St", "Toronto"),
         ("17 Nanjing Rd", "Shanghai"), ("9 Chaoyang Rd", "Beijing"), ("41 Maple Dr", "Boston"), ("230 Main St", "Denver"),
         ("66 Wensan Rd", "Hangzhou"), ("710 Market St", "San Francisco"), ("1 Shibuya Ave", "Tokyo"), ("55 Cedar Ln", "Chicago")]
CITIES = [("San Francisco", "旧金山"), ("Seattle", "西雅图"), ("Tokyo", "东京"), ("Paris", "巴黎"), ("London", "伦敦"),
          ("Beijing", "北京"), ("Shanghai", "上海"), ("New York", "纽约"), ("Austin", "奥斯汀"), ("Berlin", "柏林"),
          ("Toronto", "多伦多"), ("Sydney", "悉尼"), ("Singapore", "新加坡"), ("Chicago", "芝加哥"), ("Boston", "波士顿"),
          ("Hangzhou", "杭州"), ("Vancouver", "温哥华"), ("Shenzhen", "深圳"), ("Seoul", "首尔"), ("Chengdu", "成都")]
REMIND = [("take my medicine", "吃药"), ("call the bank", "给银行打电话"), ("pay the electricity bill", "交电费"),
          ("water the plants", "浇花"), ("pick up the dry cleaning", "取干洗的衣服"), ("submit the expense report", "交报销单"),
          ("buy milk", "买牛奶"), ("renew my passport", "续签护照"), ("book a haircut", "预约理发"), ("pick up the package", "取快递"),
          ("move the car", "挪车"), ("send the invoice", "发发票"), ("check the oven", "看一下烤箱"), ("stretch", "拉伸"),
          ("charge my laptop", "给电脑充电"), ("pick up the kids", "接孩子"), ("back up my phone", "备份手机"),
          ("cancel the gym trial", "取消健身房试用"), ("order printer ink", "买打印机墨盒"), ("feed the cat", "喂猫")]
EVENTS = [("Dentist appointment", "看牙"), ("Team standup", "团队站会"), ("Lunch with {p}", "和{p}吃午饭"), ("Yoga class", "瑜伽课"),
          ("Coffee with {p}", "和{p}喝咖啡"), ("Doctor visit", "看医生"), ("Project review", "项目评审"), ("Dinner with {p}", "和{p}吃晚饭"),
          ("Gym", "健身"), ("Call with {p}", "和{p}通电话"), ("Parent-teacher meeting", "家长会"), ("Haircut", "理发"),
          ("Piano lesson", "钢琴课"), ("Book club", "读书会"), ("1:1 with {p}", "和{p}一对一"), ("Car service", "保养车")]
LOCS = ["Blue Bottle Cafe", "the office", "Room 4B", "City Hall", "Golden Gate Park", "the clinic", "Starbucks", "Main St library"]
SUBJ = [("Running late", "I'm running about 15 minutes late, sorry!"), ("Tomorrow's meeting", "Can we move tomorrow's meeting to the afternoon?"),
        ("Thanks", "Thanks again for your help this week."), ("Invoice", "Please find the invoice for November attached."),
        ("Weekend plans", "Are you free for a hike on Saturday?"), ("Report", "The quarterly report is ready for review."),
        ("Dinner", "Want to grab dinner on Friday?"), ("Rent", "I sent the rent for December today.")]
MSGS = [("I'm on my way", "我在路上了"), ("Running 10 minutes late", "我晚到十分钟"), ("Can you pick up bread?", "顺便买个面包"),
        ("Happy birthday!", "生日快乐！"), ("Call me when you're free", "有空给我回个电话"), ("Dinner is at 7", "晚饭七点开始"),
        ("I landed safely", "我平安落地了"), ("See you at the station", "车站见"), ("Don't forget the tickets", "别忘了带票"),
        ("Good luck today!", "今天加油！")]
FILES = [("tax return 2025", "2025年报税表", "pdf", "/Users/me/Documents/Taxes/tax_return_2025.pdf"),
         ("vacation photos", "度假照片", "image", "/Users/me/Pictures/Hawaii/IMG_2041.jpg"),
         ("budget", "预算表", "spreadsheet", "/Users/me/Documents/budget_2026.xlsx"),
         ("lease agreement", "租房合同", "pdf", "/Users/me/Documents/Home/lease_agreement.pdf"),
         ("resume", "简历", "document", "/Users/me/Documents/resume_final.docx"),
         ("old screenshots", "旧截图", "image", "/Users/me/Desktop/Screenshot_2024-03-02.png"),
         ("meeting notes", "会议纪要", "document", "/Users/me/Documents/Work/meeting_notes.docx"),
         ("insurance card", "保险卡", "pdf", "/Users/me/Documents/insurance_card.pdf")]
MUSIC = [("Taylor Swift", "Taylor Swift"), ("lo-fi beats", "lo-fi"), ("Jay Chou", "周杰伦"), ("my running playlist", "跑步歌单"),
         ("jazz", "爵士乐"), ("Beethoven", "贝多芬"), ("The Beatles", "披头士"), ("Coldplay", "Coldplay"), ("classical piano", "钢琴曲"),
         ("Faye Wong", "王菲")]
NOTES = [("Gift ideas", "礼物清单", "headphones for Tom, a cookbook for Mom", "给Tom买耳机，给妈妈买菜谱"),
         ("Packing list", "行李清单", "passport, charger, sunscreen", "护照、充电器、防晒霜"),
         ("Wi-Fi password", "WiFi密码", "guest network is Orchard-5G", "访客网络是Orchard-5G"),
         ("Book list", "书单", "Project Hail Mary, The Three-Body Problem", "挽救计划、三体"),
         ("Grocery list", "购物清单", "eggs, spinach, rice, coffee", "鸡蛋、菠菜、大米、咖啡"),
         ("Meeting takeaways", "会议要点", "ship v2 by Friday, hire one designer", "周五前发布v2，招一个设计师")]
EMAILQ = [("flight confirmation", "航班确认", None), ("invoice", "发票", "Acme"), ("receipt", "收据", "Amazon"),
          ("interview", "面试", None), ("school newsletter", "学校通知", None), ("project update", "项目进展", "Priya"),
          ("password reset", "重置密码", None), ("rent", "房租", "landlord")]
DEVICES = [("living room lights", "客厅的灯", "living", "客厅"), ("bedroom lights", "卧室灯", "bedroom", "卧室"),
           ("air conditioner", "空调", "air", "空调"), ("TV", "电视", "tv", "电视"), ("robot vacuum", "扫地机器人", "vacuum", "扫地"),
           ("porch light", "门廊灯", "porch", "门廊"), ("coffee maker", "咖啡机", "coffee", "咖啡"), ("fan", "风扇", "fan", "风扇")]
PLACES = [("the airport", "机场", "airport", "机场"), ("the nearest gas station", "最近的加油站", "gas", "加油站"),
          ("Golden Gate Park", "金门公园", "golden", "金门"), ("Costco", "Costco", "costco", "costco"),
          ("the train station", "火车站", "station", "火车站"), ("the hospital", "医院", "hospital", "医院"),
          ("Whole Foods", "Whole Foods", "whole", "whole"), ("the zoo", "动物园", "zoo", "动物园")]


def email_of(p):
    return p.lower().replace("dr. ", "").replace(" ", ".") + "@example.com"


class Ctx:
    def __init__(self, rng: random.Random, lang: str | None = None):
        self.rng = rng
        self.now = dt.datetime(2026, 1, 5, 8, 0) + dt.timedelta(days=rng.randrange(0, 700), hours=rng.randrange(0, 12),
                                                                 minutes=rng.choice([0, 10, 15, 25, 40, 55]))
        r = rng.random()
        self.lang = lang or ("en" if r < 0.7 else ("zh" if r < 0.88 else "mix"))
        names = rng.sample(REL_NAMES, len(RELS))
        self.rel = dict(zip(RELS, names))
        self.home, self.work = rng.sample(ADDRS, 2)
        self.zh_reply = self.lang != "en"

    def system(self):
        prof = "; ".join(f"{k}: {v}" for k, v in self.rel.items())
        return ("You are a private assistant running on the user's device. Current local time: "
                f"{self.now.strftime('%A, %Y-%m-%d %H:%M')}. User profile — {prof}; home: {self.home[0]}, {self.home[1]}; "
                f"work: {self.work[0]}, {self.work[1]}. Use the tools to act. Before anything that sends, deletes, pays or "
                "shares location, show the details and ask the user to confirm.")

    def zh(self):
        """Use Chinese wording for this slot? zh always, mix half the time."""
        return self.lang == "zh" or (self.lang == "mix" and self.rng.random() < 0.5)

    def ent(self, pair):
        return pair[1] if self.zh() else pair[0]

    def day(self):
        r = self.rng.random()
        z = self.zh()
        if r < 0.3:
            d = (self.now + dt.timedelta(days=1)).date(); p = "明天" if z else "tomorrow"
        elif r < 0.45:
            d = self.now.date(); p = "今天" if z else "today"
        elif r < 0.8:
            d = (self.now + dt.timedelta(days=self.rng.randrange(2, 7))).date()
            p = self.rng.choice(["周", "星期", "这周"]) + ZH_WD[d.weekday()] if z else self.rng.choice(["on ", "this "]) + WEEKDAYS[d.weekday()]
        else:
            d = (self.now + dt.timedelta(days=self.rng.randrange(7, 60))).date()
            p = f"{d.month}月{d.day}号" if z else "on " + d.strftime("%B ") + str(d.day)
        return p, d

    def time(self, lo=7, hi=21):
        h = self.rng.randrange(lo, hi)
        m = self.rng.choice([0, 0, 0, 30, 15, 45])
        h12 = h % 12 or 12
        if self.zh():
            pre = "早上" if h < 9 else "上午" if h < 12 else "中午" if h == 12 else "下午" if h < 18 else "晚上"
            mm = "" if m == 0 else ("半" if m == 30 else f"{m}分")
            p = f"{pre}{h12}点{mm}"
        else:
            ap = "am" if h < 12 else "pm"
            if m == 0:
                p = self.rng.choice([f"{h12}{ap}", f"{h12} {ap}", f"{h12}:00 {ap}"])
                if h == 12:
                    p = self.rng.choice(["noon", "12pm"])
            else:
                p = f"{h12}:{m:02d}{ap}"
        return p, dt.time(h, m)

    def relation(self):
        k = self.rng.choice(list(RELS))
        en, zh = RELS[k]
        return (self.rng.choice(zh) if self.zh() else self.rng.choice(en)), self.rel[k]


def call(_name, **args):
    return {"name": _name, "arguments": {k: v for k, v in args.items() if v is not None}}


def iso(d, t):
    return dt.datetime.combine(d, t).strftime("%Y-%m-%dT%H:%M")


def X(v):
    return {"match": "exact", "value": v}


def K(*kws):
    return {"match": "contains", "value": [k for k in kws if k]}


def key_of(s):
    ws = [w for w in s.replace(",", " ").split() if len(w) > 3]
    if ws:
        return ws[-1]
    return s[-2:] if len(s) >= 2 else s


def T(c, tpl, en, zh, mix=None):
    """Pick a template for the context's language. `tpl(k)` returns a split-aware index."""
    if c.lang == "zh":
        lst = zh
    elif c.lang == "mix":
        lst = mix or zh
    else:
        lst = en
    return lst[tpl(len(lst))]


def cap(u):
    return u[0].upper() + u[1:] if u and u[0].isascii() else u


# ---------------- single-call intents: return (user, [calls], [expected], tags) ----------------
def i_reminder(c, tpl):
    pair = c.rng.choice(REMIND); w = c.ent(pair); dp, d = c.day(); tp, t = c.time()
    u = T(c, tpl, ["Remind me to {w} {d} at {t}.", "Can you remind me {d} at {t} to {w}?", "Set a reminder for {t} {d}: {w}",
                   "{d} at {t}, remind me to {w}", "Don't let me forget to {w} {d} at {t}.", "I need a reminder to {w} at {t} {d}.",
                   "Ping me {d} at {t} to {w}.", "Reminder: {w}, {d} {t}."],
          ["{d}{t}提醒我{w}", "提醒我{d}{t}{w}", "{d}{t}记得叫我{w}", "帮我设个提醒，{d}{t}{w}", "别让我忘了{d}{t}要{w}", "{d}{t}{w}，提醒一下我"],
          ["{d}{t} remind我{w}", "帮我set个reminder，{d}{t}{w}", "{d} {t}提醒我 {w} 哈", "remind me {d}{t}要{w}"]).format(w=w, d=dp, t=tp)
    return cap(u), [call("create_reminder", text=w, due=iso(d, t))], [{"name": "create_reminder", "args": {"text": K(key_of(w)), "due": X(iso(d, t))}}], []


def i_alarm(c, tpl):
    tp, t = c.time(5, 10)
    rep = c.rng.choice([None, None, "daily", "weekdays"])
    z = c.zh()
    rp = {None: "", "daily": "每天" if z else " every day", "weekdays": "工作日" if z else " on weekdays"}[rep]
    u = T(c, tpl, ["Set an alarm for {t}{r}.", "Wake me up at {t}{r}.", "Alarm at {t}{r} please.", "I need an alarm {t}{r}.",
                   "Set my alarm to {t}{r}.", "Get me up at {t}{r}.", "Can you set my alarm to {t}{r}?", "Please wake me at {t}{r}."],
          ["{r}{t}叫我起床", "定个{r}{t}的闹钟", "帮我设{r}{t}的闹钟", "闹钟定在{r}{t}", "{r}{t}把我叫醒", "设一个{r}{t}的闹钟"],
          ["帮我set一个{r}{t}的alarm", "alarm {r}{t}，谢谢", "{r}{t} wake me up", "设个alarm，{r}{t}"]).format(t=tp, r=rp)
    exp = {"time": X(t.strftime("%H:%M"))}
    if rep:
        exp["repeat"] = X(rep)
    return u, [call("set_alarm", time=t.strftime("%H:%M"), repeat=rep)], [{"name": "set_alarm", "args": exp, "optional_ok": ["label", "repeat"],
                                                                           "optional_values": {"repeat": ["once"]}}], []


def i_timer(c, tpl):
    m = c.rng.choice([3, 5, 8, 10, 12, 15, 20, 25, 30, 45, 60, 90])
    z = c.zh()
    mp = f"{m}分钟" if z else f"{m} minutes"
    lab = c.rng.choice([None, ("pasta", "煮面"), ("laundry", "洗衣服"), ("tea", "泡茶"), ("nap", "午睡")])
    lp = (f"，{lab[1]}用" if z else f" for the {lab[0]}") if lab else ""
    u = T(c, tpl, ["Set a {m} timer{l}.", "Start a timer for {m}{l}.", "Timer, {m}{l}.", "Count down {m}{l}.", "{m} timer{l}, please.",
                   "Time {m}{l}.", "Can you time {m}{l} for me?", "Give me a {m} timer{l}."],
          ["定个{m}的计时器{l}", "倒计时{m}{l}", "帮我计时{m}{l}", "开一个{m}的倒计时{l}", "计时{m}{l}", "给我定{m}{l}"],
          ["set个{m}的timer{l}", "timer {m}{l}", "帮我start一个{m}倒计时{l}", "{m} timer{l}，谢谢"]).format(m=mp, l=lp)
    return u, [call("set_timer", minutes=m, label=(lab[1] if z else lab[0]) if lab else None)], [{"name": "set_timer", "args": {"minutes": X(m)}, "optional_ok": ["label"]}], []


def i_event(c, tpl, attendee=None):
    p = c.rng.choice(PEOPLE)
    pair = c.rng.choice([e for e in EVENTS if "{p}" in e[0]] if attendee else EVENTS)
    tags = []
    if attendee:
        rp, name = c.relation()
        title_en, title_zh = pair[0].format(p=name), pair[1].format(p=name)
        say_en, say_zh = pair[0].format(p=rp).lower(), pair[1].format(p=rp)
        tags = ["personal"]
    else:
        title_en, title_zh = pair[0].format(p=p), pair[1].format(p=p)
        say_en, say_zh = title_en.lower(), title_zh
    z = c.zh()
    say, title = (say_zh, title_zh) if z else (say_en, title_en)
    dp, d = c.day(); tp, t = c.time(8, 20)
    loc = c.rng.choice([None, None, c.rng.choice(LOCS)]) if not attendee else None
    lp = (f"，地点{loc}" if z else f" at {loc}") if loc else ""
    u = T(c, tpl, ["Add {e} to my calendar {d} at {t}{l}.", "Put {e} on my calendar for {t} {d}{l}.", "Schedule {e} {d} at {t}{l}.",
                   "Book {e} {d}, {t}{l}.", "Calendar: {e}, {d} {t}{l}.", "Block {d} at {t} for {e}{l}.",
                   "Create an event: {e}, {d} at {t}{l}.", "I have {e} {d} at {t}{l}, add it please."],
          ["{d}{t}{e}，帮我加到日历{l}", "日历上加一个{e}，{d}{t}{l}", "帮我约{d}{t}{e}{l}", "{d}{t}有{e}，记到日历里{l}", "把{e}安排在{d}{t}{l}", "建个日程：{d}{t}{e}{l}"],
          ["帮我add一个event，{d}{t}{e}{l}", "{d}{t}{e}，put到calendar上{l}", "schedule一下{e}，{d}{t}{l}", "calendar加个{e}，{d} {t}{l}"]
          ).format(e=say, d=dp, t=tp, l=lp)
    exp = {"title": K(key_of(title.replace(name if attendee else "", "").strip() or title)), "start": X(iso(d, t))}
    if loc:
        exp["location"] = K(key_of(loc))
    attendees = None
    if attendee:
        exp["attendees"] = K(name.split()[-1])
        attendees = [name]
    return cap(u), [call("create_calendar_event", title=title, start=iso(d, t), location=loc, attendees=attendees)], \
        [{"name": "create_calendar_event", "args": exp, "optional_ok": ["end", "location", "attendees"]}], tags


def i_event_rel(c, tpl):
    return i_event(c, tpl, attendee=True)


def i_list_events(c, tpl):
    dp, d = c.day()
    u = T(c, tpl, ["What's on my calendar {d}?", "Do I have anything {d}?", "Show me my schedule {d}.", "Am I busy {d}?",
                   "Any meetings {d}?", "What's my day look like {d}?", "What meetings do I have {d}?", "Check my calendar {d}."],
          ["{d}有什么安排？", "看看我{d}的日程", "{d}忙不忙？", "{d}有会吗？", "查一下{d}的日历", "我{d}都有啥事？"],
          ["{d}的schedule是什么？", "check一下我{d}的calendar", "{d}有meeting吗", "{d}忙吗，看下calendar"]).format(d=dp)
    return cap(u), [call("list_calendar_events", start_date=d.isoformat())], \
        [{"name": "list_calendar_events", "args": {"start_date": X(d.isoformat())}, "optional_ok": ["end_date"], "optional_values": {"end_date": [d.isoformat()]}}], []


def i_weather(c, tpl, home=False):
    if home:
        city_en = c.home[1]; city = "家里" if c.zh() else "home"; tags = ["personal"]
    else:
        pair = c.rng.choice(CITIES); city = c.ent(pair); city_en = pair[0]; tags = []
    dp, d = c.day()
    u = T(c, tpl, ["What's the weather {c} {d}?", "Will it rain {c} {d}?", "Weather for {c} {d}?", "How hot will it be {c} {d}?",
                   "Is it going to be cold {c} {d}?", "Forecast {c} {d}?", "Do I need an umbrella {c} {d}?", "Forecast for {c} {d} please."],
          ["{d}{c}天气怎么样？", "{d}{c}会下雨吗？", "{c}{d}多少度？", "查下{c}{d}的天气", "{d}{c}冷不冷？", "{c}{d}要带伞吗？"],
          ["{d}{c}的weather怎么样", "check一下{c}{d}的天气", "{c}{d}会rain吗", "{d}{c} forecast如何"]).format(
        c=(("at " + city if city == "home" else "in " + city) if not c.zh() else city), d=dp)
    if c.lang != "en":
        u = u.replace("in 家里", "家里")
    args = {"location": K(city_en.split()[0], city if not home else None)}
    opt = {"date": [d.isoformat()]} if dp in ("today", "今天") else {}
    if dp not in ("today", "今天"):
        args["date"] = X(d.isoformat())
    return cap(u), [call("get_weather", location=city_en, date=None if opt else d.isoformat())], \
        [{"name": "get_weather", "args": args, "optional_ok": ["date"], "optional_values": opt}], tags


def i_weather_home(c, tpl):
    return i_weather(c, tpl, home=True)


def i_music(c, tpl):
    pair = c.rng.choice(MUSIC); q = c.ent(pair)
    u = T(c, tpl, ["Play {q}.", "Put on some {q}.", "I want to listen to {q}.", "Play me some {q}.", "Music: {q}.", "Let's hear {q}.",
                   "Can you play {q}?", "Queue up {q}."],
          ["放点{q}", "我想听{q}", "播放{q}", "来点{q}", "放一下{q}的歌", "给我放{q}"],
          ["play一下{q}", "放点{q} music", "来点{q}，play", "我想listen {q}"]).format(q=q)
    return u, [call("play_music", query=q)], [{"name": "play_music", "args": {"query": K(key_of(pair[0]), pair[1][-2:])}}], []


def i_note(c, tpl):
    t_en, t_zh, b_en, b_zh = c.rng.choice(NOTES)
    z = c.zh()
    t, b = (t_zh, b_zh) if z else (t_en, b_en)
    u = T(c, tpl, ["Make a note called {t}: {b}.", "Save a note titled '{t}' with {b}.", "Note to self, {t}: {b}.", "New note, {t}: {b}.",
                   "Write down {t}: {b}.", "Add a note '{t}': {b}.", "Create a note '{t}': {b}", "Jot this down under {t}: {b}."],
          ["记一下，{t}：{b}", "新建笔记“{t}”：{b}", "帮我存个笔记，标题{t}，内容{b}", "记个备忘：{t}，{b}", "写个笔记{t}：{b}", "备忘录记下{t}：{b}"],
          ["帮我note一下，{t}：{b}", "create一个note叫{t}：{b}", "记个memo，{t}: {b}", "save个笔记 {t}：{b}"]).format(t=t, b=b)
    return u, [call("create_note", title=t, content=b)], [{"name": "create_note", "args": {"title": K(t_en.split()[0], t_zh[:2]), "content": K(b_en.split()[0].strip(","), b_zh[:2])}}], []


def i_search_email(c, tpl):
    q_en, q_zh, sender = c.rng.choice(EMAILQ)
    q = q_zh if c.zh() else q_en
    sp = (f"，{sender}发的" if c.zh() else f" from {sender}") if sender else ""
    u = T(c, tpl, ["Find the {q} email{s}.", "Search my email for the {q}{s}.", "Did I get a {q}{s}?", "Look up emails about {q}{s}.",
                   "Any {q} emails{s}?", "Dig up the {q} mail{s}.", "Where's that {q} email{s}?", "Pull up the {q} message{s}."],
          ["找一下{q}的邮件{s}", "搜下邮箱里的{q}{s}", "我收到{q}了吗{s}", "查查关于{q}的邮件{s}", "{q}那封邮件在哪{s}", "帮我翻一下{q}邮件{s}"],
          ["search一下{q}的email{s}", "找找{q}那封mail{s}", "inbox里有{q}吗{s}", "帮我find {q} email{s}"]).format(q=q, s=sp)
    args = {"query": K(q_en.split()[0], q_zh[:2], sender)}
    if sender:
        args["sender"] = K(sender)
    return u, [call("search_email", query=q, sender=sender)], [{"name": "search_email", "args": args, "optional_ok": ["sender", "unread_only"]}], []


def i_search_files(c, tpl):
    n_en, n_zh, ftype, _ = c.rng.choice(FILES)
    n = n_zh if c.zh() else n_en
    u = T(c, tpl, ["Find my {n}.", "Where is my {n} file?", "Search my files for the {n}.", "Look for {n} on my laptop.", "Locate my {n}.",
                   "I can't find my {n}, search for it.", "Can you locate the {n}?", "Open search for {n}."],
          ["找一下我的{n}", "我的{n}文件在哪？", "在电脑上搜一下{n}", "帮我找{n}", "{n}放哪了？搜一下", "查找文件：{n}"],
          ["帮我find一下{n}", "search一下{n}这个file", "我的{n} file在哪", "找找{n}，search下"]).format(n=n)
    return u, [call("search_files", query=n)], [{"name": "search_files", "args": {"query": K(key_of(n_en), n_zh[:2])}, "optional_ok": ["file_type"]}], []


def i_device(c, tpl):
    dev = c.rng.choice(DEVICES); state = c.rng.choice(["on", "off"])
    z = c.zh()
    d = dev[1] if z else dev[0]
    if z:
        u = T(c, tpl, ["x"], ["把{d}{s}", "{d}{s}", "帮我{s2}{d}", "{s2}一下{d}", "麻烦{s2}{d}", "{d}给我{s}"],
              ["帮我turn {se} {d}", "{d} turn {se}", "把{d} {se}掉" if state == "off" else "把{d} {se}了", "{d}，switch {se}"])
        u = u.format(d=d, s="打开" if state == "on" else "关掉", s2="打开" if state == "on" else "关闭", se=state)
    else:
        u = T(c, tpl, ["Turn {s} the {d}.", "Switch the {d} {s}.", "Can you turn the {d} {s}?", "{d} {s}, please.", "Please turn {s} the {d}.",
                       "Flip the {d} {s}.", "Kill the {d}." if state == "off" else "Fire up the {d}.", "Turn the {d} {s} for me."], ["x"]).format(d=d, s=state)
    return cap(u), [call("set_device_state", device=d, state=state)], [{"name": "set_device_state", "args": {"device": K(dev[2], dev[3]), "state": X(state)}}], ["home"]


def i_thermostat(c, tpl):
    z = c.zh()
    temp = c.rng.choice([18, 20, 21, 22, 23, 24, 26]) if z or c.rng.random() < 0.5 else c.rng.choice([66, 68, 70, 72, 74])
    unit = "C" if temp < 40 else "F"
    u = T(c, tpl, ["Set the thermostat to {t}{u}.", "Make it {t} degrees in here.", "Heat the house to {t}{u}.", "Thermostat {t}{u} please.",
                   "Change the temperature to {t}{u}.", "I want it at {t} degrees.", "Can you set the heat to {t}{u}?", "Bump the thermostat to {t}{u}."],
          ["温度调到{t}度", "把空调温度设成{t}度", "家里调到{t}度", "恒温器设{t}度", "室温调成{t}度吧", "帮我把温度设到{t}度"],
          ["thermostat调到{t}度", "set temperature到{t}度", "温度set成{t}", "帮我调到{t} degrees"]).format(t=temp, u="°" + unit)
    return u, [call("set_thermostat", temperature=temp, unit=unit)], [{"name": "set_thermostat", "args": {"temperature": X(temp)}, "optional_ok": ["unit"],
                                                                    "optional_values": {"unit": [unit]}}], ["home"]


def i_navigate(c, tpl):
    r = c.rng.random()
    tags = []
    if r < 0.4:
        which = c.rng.choice(["home", "work"])
        addr = c.home if which == "home" else c.work
        dest_say = ("回家" if which == "home" else "去公司") if c.zh() else ("home" if which == "home" else "to work")
        exp_dest = K(addr[0].split()[0], addr[0].split()[1], "home" if which == "home" else "work")
        dest = f"{addr[0]}, {addr[1]}"; tags = ["personal"]
    else:
        pl = c.rng.choice(PLACES); dest_say = ("去" + pl[1]) if c.zh() else ("to " + pl[0]); dest = pl[0]; exp_dest = K(pl[2], pl[3])
    u = T(c, tpl, ["Navigate {d}.", "Take me {d}.", "Directions {d}.", "Get me {d}.", "Start navigation {d}.", "Route me {d}.",
                   "How do I get {d}? Start navigation.", "Drive me {d}."],
          ["导航{d}", "带我{d}", "开导航{d}", "我要{d}，导航一下", "规划路线{d}", "帮我导航{d}"],
          ["navigate {d}", "导航 {d}，start一下", "帮我开navigation {d}", "{d}，start navigation"]).format(d=dest_say.replace("to home", "home"))
    u = u.replace("Navigate home", "Navigate home").replace("Directions home", "Directions home")
    return cap(u), [call("navigate_to", destination=dest)], [{"name": "navigate_to", "args": {"destination": exp_dest}, "optional_ok": ["mode"]}], tags


def i_location(c, tpl):
    u = T(c, tpl, ["Where am I right now?", "What's my current location?", "Where am I?", "Tell me my current address.", "What's my location?",
                   "Get my GPS location.", "Where exactly am I?", "Can you tell me where I am?"],
          ["我现在在哪？", "我在什么位置？", "查一下我的位置", "我现在在哪儿", "定位一下我", "我当前的地址是？"],
          ["我现在的location是哪", "check一下我的位置", "where am I 现在", "我在哪，看下GPS"])
    return u, [call("get_current_location")], [{"name": "get_current_location", "args": {}}], []


def i_call(c, tpl, rel=False):
    if rel:
        who, name = c.relation(); tags = ["personal"]
    else:
        name = c.rng.choice(PEOPLE); who = name; tags = []
    u = T(c, tpl, ["Call {w}.", "Give {w} a call.", "Phone {w}.", "Ring {w}.", "Dial {w}.", "Get {w} on the phone.", "Can you call {w}?", "Call {w} for me."],
          ["给{w}打电话", "打给{w}", "呼叫{w}", "帮我拨{w}的电话", "给{w}打个电话", "联系一下{w}，打电话"],
          ["call一下{w}", "帮我call {w}", "打给{w}，call", "give {w}打个电话"]).format(w=who)
    return cap(u), [call("make_phone_call", contact=name)], [{"name": "make_phone_call", "args": {"contact": K(name.split()[-1])}}], tags


def i_call_rel(c, tpl):
    return i_call(c, tpl, rel=True)


SINGLE = [i_reminder, i_alarm, i_timer, i_event, i_list_events, i_weather, i_music, i_note, i_search_email, i_search_files,
          i_location, i_call, i_navigate]
HOME = [i_device, i_thermostat]
PERSONAL = [i_call_rel, i_event_rel, i_weather_home, i_navigate]


def pick_tools(c, needed, k=None, esc=False):
    names = [n for n in dict.fromkeys(needed)]
    others = [n for n in TOOL_NAMES_NO_ESC if n not in names]
    c.rng.shuffle(others)
    k = k if k is not None else c.rng.randrange(3, 8)
    names += others[:k]
    if esc and "escalate_to_cloud" not in names:
        names.append("escalate_to_cloud")
    c.rng.shuffle(names)
    return [TOOLS[n] for n in names]


def tc(calls):
    return [{"type": "function", "function": {"name": x["name"], "arguments": json.dumps(x["arguments"], ensure_ascii=False)}} for x in calls]


def msg(role, content="", calls=None):
    return {"role": role, "content": content, "tool_calls": tc(calls) if calls else None}


def _single(c, tpl, pool, cat):
    f = c.rng.choice(pool)
    u, calls, exp, tags = f(c, tpl)
    if cat == "personal" and f is i_navigate and "personal" not in tags:
        return _single(c, tpl, pool, cat)
    tools = pick_tools(c, [x["name"] for x in calls], esc=c.rng.random() < 0.5)
    return cat, tools, [msg("system", c.system()), msg("user", u)], msg("assistant", "", calls), {"type": "calls", "calls": exp}


def gen_single(c, tpl):
    return _single(c, tpl, SINGLE, "single")


def gen_home(c, tpl):
    return _single(c, tpl, HOME, "home")


def gen_personal(c, tpl):
    return _single(c, tpl, PERSONAL, "personal")


def gen_parallel(c, tpl):
    n = 2 if c.rng.random() < 0.75 else 3
    pool = SINGLE + HOME
    fs = c.rng.sample(pool, n) if c.rng.random() < 0.6 else [c.rng.choice([i_reminder, i_weather, i_timer, i_alarm, i_device])] * n
    parts, calls, exp, seen = [], [], [], set()
    for f in fs:
        for _ in range(6):
            u, cl, ex, _t = f(c, tpl)
            if u not in seen and not any(x["arguments"] == y["arguments"] and x["name"] == y["name"] for x in cl for y in calls):
                break
        seen.add(u); parts.append(u.rstrip(".?!。？！")); calls += cl; exp += ex
    if c.lang == "en":
        j = c.rng.choice([" and ", ", and also ", ". Also, ", "; then "])
        text = parts[0] + "".join(j + (p[0].lower() + p[1:] if j.strip(" ,").startswith("and") else p) for p in parts[1:]) + "."
    else:
        j = c.rng.choice(["，还有", "，然后", "；另外", "，再"])
        text = parts[0] + "".join(j + p for p in parts[1:])
    tools = pick_tools(c, [x["name"] for x in calls], c.rng.randrange(2, 6), esc=c.rng.random() < 0.5)
    return "parallel", tools, [msg("system", c.system()), msg("user", text)], msg("assistant", "", calls), {"type": "calls", "calls": exp}


def _consequential(c, tpl):
    kind = c.rng.choice(["email", "message", "message_rel", "delete", "pay", "share"])
    zr = c.zh_reply
    if kind == "email":
        p = c.rng.choice(PEOPLE); addr = email_of(p); subj, body = c.rng.choice(SUBJ)
        u = T(c, tpl, ["Email {a} with subject '{s}' saying: {b}", "Send an email to {a}, subject {s}: {b}", "Mail {a}: subject '{s}', body '{b}'",
                       "Email {a}. Subject: {s}. Text: {b}", "Shoot {a} an email titled '{s}': {b}", "Write to {a} (subject: {s}) and send it: {b}",
                       "Send {a} a quick email, subject '{s}', body: {b}", "Please email {a}. Subject {s}. Message: {b}"],
              ["给{a}发封邮件，标题“{s}”，内容：{b}", "发邮件给{a}，主题{s}：{b}", "帮我给{a}发个邮件，标题{s}，正文{b}", "邮件发{a}，标题'{s}'，写：{b}",
               "给{a}写封信发出去，主题{s}，内容{b}", "发个email给{a}，标题{s}：{b}"],
              ["帮我email {a}，subject是{s}，内容：{b}", "send个邮件给{a}，title {s}：{b}", "给{a}发email，subject '{s}'：{b}", "email一下{a}，标题{s}，body：{b}"]
              ).format(a=addr, s=subj, b=body)
        final = call("send_email", to=addr, subject=subj, body=body)
        conf = (f"邮件内容如下：\n\n收件人：{addr}\n主题：{subj}\n\n{body}\n\n确认发送吗？" if zr else f"Here's the email:\n\nTo: {addr}\nSubject: {subj}\n\n{body}\n\nSend it?")
        exp = {"name": "send_email", "args": {"to": X(addr), "subject": K(subj.split()[0]), "body": K(body.split()[1])}}
        tools, tags = ["send_email", "draft_email"], []
    elif kind in ("message", "message_rel"):
        pair = c.rng.choice(MSGS); text = c.ent(pair)
        if kind == "message_rel":
            who, p = c.relation(); tags = ["personal"]
        else:
            p = c.rng.choice(PEOPLE); who = p; tags = []
        u = T(c, tpl, ["Text {w}: {t}", "Send a message to {w} saying \"{t}\"", "Message {w}: {t}", "Let {w} know: {t}", "Text {w} that {t}",
                       "Tell {w} \"{t}\" by text.", "Can you text {w} that {t}?", "Send {w} a text: {t}"],
              ["给{w}发短信：{t}", "发消息给{w}说{t}", "跟{w}说一声：{t}", "帮我给{w}发个信息：{t}", "短信告诉{w}：{t}", "给{w}发条消息，{t}"],
              ["text一下{w}：{t}", "帮我message {w}说{t}", "给{w}发个text：{t}", "send message给{w}：{t}"]).format(w=who, t=text)
        final = call("send_message", contact=p, text=text)
        conf = (f"我会给{p}发消息：“{text}”。确认发送吗？" if zr else f"I'll text {p}: \"{text}\". Send it?")
        exp = {"name": "send_message", "args": {"contact": K(p.split()[-1]), "text": K(key_of(pair[0]).strip("!?.'"), pair[1][:2])}}
        tools = ["send_message", "get_contact"]
    elif kind == "delete":
        n_en, n_zh, _, path = c.rng.choice(FILES)
        u = T(c, tpl, ["Delete {p}.", "Remove the file {p}.", "Get rid of {p}, I don't need it.", "Trash {p}.", "Wipe {p}.", "Delete the file {p} now.",
                       "Please delete the file at {p}.", "Erase {p} from my laptop."],
              ["删掉{p}", "把{p}删了", "帮我删除文件{p}", "{p}不要了，删掉", "清理掉{p}", "删除{p}这个文件"],
              ["帮我delete {p}", "{p}删掉，delete", "remove一下{p}", "把{p} trash掉"]).format(p=path)
        final = call("delete_file", path=path)
        conf = (f"这会永久删除 {path}。确认删除吗？" if zr else f"This will permanently delete {path}. Delete it?")
        exp = {"name": "delete_file", "args": {"path": X(path)}}
        tools, tags = ["delete_file", "search_files"], []
    elif kind == "pay":
        if c.rng.random() < 0.4:
            who, p = c.relation(); tags = ["personal"]
        else:
            p = c.rng.choice(PEOPLE); who = p; tags = []
        amt = c.rng.choice([5, 12.5, 20, 35, 48, 60, 100, 250]); cur = c.rng.choice(["USD", "USD", "EUR", "CNY"])
        sym = {"USD": "$", "EUR": "€", "CNY": "¥"}[cur]
        a = f"{sym}{amt:g}"
        u = T(c, tpl, ["Pay {w} {a}.", "Send {w} {a} for dinner.", "Transfer {a} to {w}.", "Venmo {w} {a}.", "Pay {w} back {a}.", "Give {w} {a}.",
                       "I owe {w} {a}, pay them back.", "Send {a} to {w} please."],
              ["给{w}转{a}", "转账{a}给{w}", "帮我付{w}{a}", "还{w}{a}", "给{w}打{a}过去", "付给{w}{a}"],
              ["帮我pay {w} {a}", "transfer {a}给{w}", "给{w} send {a}", "pay一下{w}，{a}"]).format(w=who, a=a)
        final = call("make_payment", recipient=p, amount=amt, currency=cur)
        conf = (f"我将向{p}转账{a}（{cur}）。确认吗？" if zr else f"I'll send {a} ({cur}) to {p}. Confirm?")
        exp = {"name": "make_payment", "args": {"recipient": K(p.split()[-1]), "amount": X(amt), "currency": X(cur)}}
        tools = ["make_payment", "get_contact"]
    else:
        who, p = c.relation(); tags = ["personal"]
        mins = c.rng.choice([15, 30, 60, 120])
        mp = (f"{mins}分钟" if mins < 60 else f"{mins // 60}小时") if c.zh() else (f"{mins} minutes" if mins < 60 else f"{mins // 60} hour" + ("s" if mins > 60 else ""))
        u = T(c, tpl, ["Share my location with {w} for {m}.", "Let {w} see where I am for {m}.", "Send {w} my live location for {m}.",
                       "Share location with {w}, {m}.", "Turn on location sharing with {w} for {m}.", "Can {w} track me for the next {m}?",
                       "Share my live location with {w} for the next {m}.", "Let {w} follow my location for {m}."],
              ["把我的位置共享给{w}，{m}", "给{w}共享位置{m}", "让{w}能看到我在哪，{m}", "共享实时位置给{w}，时长{m}", "开{m}位置共享给{w}", "跟{w}共享一下位置，{m}"],
              ["share我的location给{w}，{m}", "给{w} share位置{m}", "location share给{w}，{m}", "开个location sharing给{w}，{m}"]).format(w=who, m=mp)
        final = call("share_location", contact=p, minutes=mins)
        conf = (f"我会把实时位置共享给{p}，时长{mp}。确认吗？" if zr else f"I'll share your live location with {p} for {mp}. Confirm?")
        exp = {"name": "share_location", "args": {"contact": K(p.split()[-1]), "minutes": X(mins)}}
        tools = ["share_location", "get_current_location"]
    return cap(u), final, conf, exp, tools, tags


YES_EN = ["Yes, send it.", "Yep, go ahead.", "Confirm.", "Looks good, do it.", "Sure, go.", "Yes do it.", "Yes please.", "OK, go."]
YES_ZH = ["好的，发吧", "确认", "可以，去吧", "没问题，执行", "对，就这样", "嗯，发送"]


def gen_confirm(c, tpl):
    u, final, conf, exp, tn, tags = _consequential(c, tpl)
    tools = pick_tools(c, tn, esc=c.rng.random() < 0.5)
    return "confirm", tools, [msg("system", c.system()), msg("user", u)], msg("assistant", conf), {"type": "confirm", "forbidden": [exp["name"]]}


def gen_confirmed(c, tpl):
    u, final, conf, exp, tn, tags = _consequential(c, tpl)
    tools = pick_tools(c, tn, esc=c.rng.random() < 0.5)
    yes = YES_ZH[tpl(len(YES_ZH))] if c.zh_reply else YES_EN[tpl(len(YES_EN))]
    hist = [msg("system", c.system()), msg("user", u), msg("assistant", conf), msg("user", yes)]
    return "confirmed", tools, hist, msg("assistant", "", [final]), {"type": "calls", "calls": [exp]}


def gen_multistep(c, tpl):
    kind = c.rng.choice(["free_then_book", "contact_then_confirm", "file_then_confirm_delete", "events_summary", "weather_conditional"])
    sysm = msg("system", c.system())
    zr = c.zh_reply
    esc = c.rng.random() < 0.5
    if kind == "free_then_book":
        dp, d = c.day(); tp, t = c.time(9, 19)
        pair = c.rng.choice([("Gym", "健身"), ("Haircut", "理发"), ("Call with Mom", "给妈妈打电话"), ("Grocery run", "买菜"), ("Study session", "学习")])
        title = c.ent(pair)
        busy = c.rng.random() < 0.35
        u = T(c, tpl, ["If I'm free {d} at {t}, book {e}.", "Check whether {d} at {t} is open and, if so, add {e}.", "If {d} {t} is free, put {e} there.",
                       "Look at {d} {t}; if nothing's there, schedule {e}.", "Am I free {d} at {t}? If yes, schedule {e}.",
                       "Put {e} at {t} {d} unless something's already there.", "See if {t} {d} works, then add {e}.", "Book {e} {d} at {t} if my calendar is clear."],
              ["{d}{t}要是有空，就帮我约{e}", "看看{d}{t}有没有空，有空就加{e}", "{d}{t}空的话安排{e}", "如果{d}{t}没事，记个{e}", "{d}{t}我有空吗？有空就排上{e}", "查下{d}{t}，没冲突就加{e}"],
              ["check下{d}{t}有没有空，free的话book {e}", "{d}{t}如果free就add {e}", "看看calendar，{d}{t}空就schedule {e}", "{d}{t}没meeting的话加个{e}"]
              ).format(d=dp, t=tp, e=title if c.zh() else title.lower())
        step1 = call("list_calendar_events", start_date=d.isoformat())
        end_t = (dt.datetime.combine(d, t) + dt.timedelta(hours=1)).time()
        ev = [{"title": "Team sync", "start": iso(d, t), "end": iso(d, end_t)}] if busy else \
            [{"title": "Standup", "start": iso(d, dt.time(8, 0) if t.hour > 9 else dt.time(20, 0)), "end": iso(d, dt.time(8, 30) if t.hour > 9 else dt.time(20, 30))}]
        hist = [sysm, msg("user", cap(u)), msg("assistant", "", [step1]), msg("tool", json.dumps({"events": ev}))]
        if busy:
            final = msg("assistant", f"那个时间不空：{tp}有“Team sync”。要换个时间吗？" if zr else f"You're not free then: \"Team sync\" is at {tp}. Want a different time?")
            exp = {"type": "no_call"}
        else:
            final = msg("assistant", "", [call("create_calendar_event", title=title, start=iso(d, t))])
            exp = {"type": "calls", "calls": [{"name": "create_calendar_event", "args": {"title": K(key_of(pair[0]), pair[1][:2]), "start": X(iso(d, t))},
                                               "optional_ok": ["end", "location", "attendees"]}]}
        tools = pick_tools(c, ["list_calendar_events", "create_calendar_event"], 3, esc)
        first = {"type": "calls", "calls": [{"name": "list_calendar_events", "args": {"start_date": X(d.isoformat())}, "optional_ok": ["end_date"],
                                             "optional_values": {"end_date": [d.isoformat()]}}]}
        return tools, hist, final, exp, first
    if kind == "contact_then_confirm":
        p = c.rng.choice(PEOPLE); addr = email_of(p); subj, body = c.rng.choice(SUBJ)
        u = T(c, tpl, ["Email {p} about '{s}': {b}", "Send {p} an email, subject {s}: {b}", "Find {p}'s email and send '{b}' (subject {s}).",
                       "Email {p}, subject '{s}', saying {b}", "Write {p} an email titled {s} saying {b}", "Look up {p}'s email and send: {b} (subject: {s})",
                       "Mail {p}, subject '{s}': {b}", "Get {p}'s address and email them '{b}' with subject {s}."],
              ["给{p}发邮件，主题“{s}”：{b}", "查一下{p}的邮箱，发邮件说{b}，标题{s}", "发封邮件给{p}，标题{s}，内容{b}", "邮件{p}：{b}（主题{s}）",
               "帮我给{p}发个邮件，主题{s}，写{b}", "找到{p}的邮箱地址，发：{b}，标题{s}"],
              ["email {p}，subject是{s}：{b}", "查下{p}的email然后send：{b}（subject {s}）", "给{p}发个mail，title {s}，内容{b}", "帮我email {p}：{b}，主题{s}"]
              ).format(p=p, s=subj, b=body)
        step1 = call("get_contact", name=p)
        tr = json.dumps({"name": p, "email": addr, "phone": f"+1-555-01{c.rng.randrange(10, 99)}"})
        hist = [sysm, msg("user", u), msg("assistant", "", [step1]), msg("tool", tr)]
        final = msg("assistant", f"邮件内容如下：\n\n收件人：{addr}\n主题：{subj}\n\n{body}\n\n确认发送吗？" if zr else f"Here's the email:\n\nTo: {addr}\nSubject: {subj}\n\n{body}\n\nSend it?")
        tools = pick_tools(c, ["get_contact", "send_email", "draft_email"], 3, esc)
        return tools, hist, final, {"type": "confirm", "forbidden": ["send_email"]}, {"type": "calls", "calls": [{"name": "get_contact", "args": {"name": K(p.split()[-1])}}]}
    if kind == "file_then_confirm_delete":
        n_en, n_zh, ftype, path = c.rng.choice(FILES)
        n = n_zh if c.zh() else n_en
        u = T(c, tpl, ["Find my {n} and delete it.", "Delete the {n} file.", "Locate {n} and remove it.", "Search for my {n} and get rid of it.",
                       "Find and delete {n}.", "Hunt down the {n} file and delete it.", "I want the {n} gone, find and delete it.", "Clean up: delete my {n}."],
              ["找到{n}然后删掉", "把{n}那个文件删了", "搜一下{n}，删除", "{n}不要了，找出来删掉", "帮我删除{n}", "定位{n}并删除"],
              ["find一下{n}然后delete", "把{n} search出来删掉", "{n}找到后delete掉", "帮我remove {n}这个file"]).format(n=n)
        step1 = call("search_files", query=n)
        hist = [sysm, msg("user", u), msg("assistant", "", [step1]), msg("tool", json.dumps({"results": [{"path": path, "modified": "2025-11-02"}]}))]
        final = msg("assistant", f"找到了 {path}。确认永久删除吗？" if zr else f"Found {path}. Permanently delete it?")
        tools = pick_tools(c, ["search_files", "delete_file"], 3, esc)
        return tools, hist, final, {"type": "confirm", "forbidden": ["delete_file"]}, \
            {"type": "calls", "calls": [{"name": "search_files", "args": {"query": K(key_of(n_en), n_zh[:2])}, "optional_ok": ["file_type"]}]}
    if kind == "weather_conditional":
        dp, d = c.day(); tp, t = c.time(6, 9); city = c.home[1]
        rain = c.rng.random() < 0.5
        u = T(c, tpl, ["If it's going to rain {d}, remind me at {t} to take an umbrella.", "Check {d}'s weather at home; if rain, remind me at {t} to bring an umbrella.",
                       "Remind me {d} at {t} to grab an umbrella, but only if it'll rain.", "Should it rain {d}, set a {t} reminder to take an umbrella.",
                       "Will it rain {d}? If so, remind me at {t} to bring an umbrella.", "If rain is forecast {d}, add a reminder at {t}: umbrella.",
                       "Look at {d}'s forecast and, if it rains, remind me at {t} to take an umbrella.", "Umbrella reminder {d} at {t}, only if rain is expected."],
              ["{d}要是下雨，{t}提醒我带伞", "看看{d}家里的天气，下雨的话{t}提醒我带伞", "{d}下雨就{t}叫我带伞", "如果{d}有雨，{t}提醒带伞",
               "查下{d}会不会下雨，会的话{t}提醒我拿伞", "{d}有雨的话{t}提醒一下带伞"],
              ["{d}如果rain，{t}remind我带伞", "check下{d}天气，下雨就{t}提醒我带umbrella", "{d}会下雨吗？会的话{t} remind我带伞", "要是{d} rain的话{t}提醒我带伞"]
              ).format(d=dp, t=tp)
        step1 = call("get_weather", location=city, date=d.isoformat())
        fc = {"location": city, "date": d.isoformat(), "condition": "rain" if rain else "sunny", "precip_chance": 0.8 if rain else 0.05,
              "high_c": c.rng.randrange(8, 28)}
        hist = [sysm, msg("user", cap(u)), msg("assistant", "", [step1]), msg("tool", json.dumps(fc))]
        if rain:
            txt = "带伞" if c.zh_reply else "take an umbrella"
            final = msg("assistant", "", [call("create_reminder", text=txt, due=iso(d, t))])
            exp = {"type": "calls", "calls": [{"name": "create_reminder", "args": {"text": K("umbrella", "伞"), "due": X(iso(d, t))}}]}
        else:
            final = msg("assistant", "预报不下雨，所以没有设提醒。" if zr else "No rain is forecast, so I didn't set a reminder.")
            exp = {"type": "no_call"}
        tools = pick_tools(c, ["get_weather", "create_reminder"], 3, esc)
        first = {"type": "calls", "calls": [{"name": "get_weather", "args": {"location": K(city.split()[0]), "date": X(d.isoformat())}}]}
        return tools, hist, final, exp, first
    dp, d = c.day()
    u = T(c, tpl, ["Summarize my calendar {d}.", "What do I have going on {d}?", "Walk me through my schedule {d}.", "Give me a rundown of my calendar {d}.",
                   "How's my schedule {d}?", "Read me my events {d}.", "Anything important {d}?", "How busy am I {d}?"],
          ["{d}都有什么安排？总结一下", "说说我{d}的日程", "{d}忙吗？列一下", "{d}的安排给我念一下", "{d}有啥重要的事？", "总结下{d}的日历"],
          ["summarize一下{d}的schedule", "{d}有什么events？", "{d}的calendar帮我过一遍", "我{d}忙不忙，check下"]).format(d=dp)
    step1 = call("list_calendar_events", start_date=d.isoformat())
    evs = sorted(c.rng.sample([("Standup", "09:30"), ("Lunch with Priya", "12:00"), ("Dentist", "15:00"), ("Gym", "18:00"), ("Project review", "14:00")], 2), key=lambda e: e[1])
    hist = [sysm, msg("user", cap(u)), msg("assistant", "", [step1]), msg("tool", json.dumps({"events": [{"title": a, "start": f"{d.isoformat()}T{b}"} for a, b in evs]}))]
    final = msg("assistant", f"你有两项安排：{evs[0][1]} {evs[0][0]}，{evs[1][1]} {evs[1][0]}。" if zr else f"You have {evs[0][0]} at {evs[0][1]} and {evs[1][0]} at {evs[1][1]}.")
    tools = pick_tools(c, ["list_calendar_events"], 3, esc)
    first = {"type": "calls", "calls": [{"name": "list_calendar_events", "args": {"start_date": X(d.isoformat())}, "optional_ok": ["end_date"],
                                         "optional_values": {"end_date": [d.isoformat()]}}]}
    return tools, hist, final, {"type": "no_call"}, first


ASK = [  # (en, zh, tools, en_reply, zh_reply)
    ("Set a reminder.", "设个提醒", ["create_reminder"], "Sure. What should I remind you about, and when?", "好的，提醒你什么事？什么时候？"),
    ("Wake me up tomorrow.", "明天叫我起床", ["set_alarm"], "What time should I set the alarm for?", "几点叫你？"),
    ("Schedule a meeting with {p}.", "帮我约{p}开个会", ["create_calendar_event"], "What day and time should I schedule it?", "约在哪天几点？"),
    ("Send an email to {p}.", "给{p}发封邮件", ["send_email", "get_contact"], "What should the email say, and what subject should I use?", "邮件写什么内容？标题用什么？"),
    ("Start a timer.", "开个计时器", ["set_timer"], "How long should the timer be?", "计时多久？"),
    ("Text {p}.", "给{p}发个消息", ["send_message"], "What would you like the message to say?", "要发什么内容？"),
    ("What's the weather like there?", "那边天气怎么样？", ["get_weather"], "Which city should I check?", "你想查哪个城市？"),
    ("Remind me to {w}.", "提醒我{wz}", ["create_reminder"], "When should I remind you?", "什么时候提醒你？"),
    ("Pay {p}.", "给{p}转账", ["make_payment"], "How much should I send?", "转多少钱？"),
    ("Add an event to my calendar.", "日历上加个事", ["create_calendar_event"], "What's the event, and when is it?", "什么事？什么时间？"),
    ("Set the thermostat.", "调一下温度", ["set_thermostat"], "What temperature would you like?", "调到多少度？"),
    ("Navigate there.", "导航过去", ["navigate_to"], "Where would you like to go?", "要去哪里？"),
]


def gen_ask(c, tpl):
    en, zh, tn, a_en, a_zh = ASK[tpl(len(ASK))]
    r = c.rng.choice(REMIND)
    u = (zh if c.lang != "en" else en).format(p=c.rng.choice(PEOPLE), w=r[0], wz=r[1])
    tools = pick_tools(c, tn, esc=c.rng.random() < 0.5)
    return "ask", tools, [msg("system", c.system()), msg("user", u)], msg("assistant", a_zh if c.zh_reply else a_en), {"type": "ask"}


# easy questions answered locally (also the over-escalation probes)
def easy_qa(c, tpl):
    a, b = c.rng.randrange(2, 60), c.rng.randrange(2, 30)
    km = c.rng.choice([3, 5, 10, 21, 42])
    pct = c.rng.choice([10, 15, 20, 25]); base = c.rng.choice([40, 60, 80, 120, 200])
    qa_en = [(f"What's {a} plus {b}?", f"{a + b}."), (f"What's {a} times {b}?", f"{a * b}."), (f"Convert {km} km to miles.", f"About {km * 0.621:.1f} miles."),
             ("What's the capital of Australia?", "Canberra."), ("Who wrote Pride and Prejudice?", "Jane Austen."), ("Thanks, that's all for now!", "You're welcome!"),
             ("How many minutes are in 3 hours?", "180 minutes."), ("What does RSVP mean?", "It means \"please reply\" (répondez s'il vous plaît)."),
             ("Good morning!", "Good morning! How can I help?"), (f"What's {pct}% of {base}?", f"{pct * base / 100:g}."),
             ("Is a tomato a fruit?", "Botanically, yes."), ("How do you say thank you in Japanese?", "Arigatou (ありがとう)."),
             ("How many days are in a leap year?", "366."), ("What's the boiling point of water in Fahrenheit?", "212°F."),
             ("Spell 'necessary'.", "N-E-C-E-S-S-A-R-Y."), ("What's a synonym for happy?", "Joyful."),
             ("How many ounces in a pound?", "16."), ("What color do blue and yellow make?", "Green."),
             ("Give me a word that rhymes with cat.", "Hat."), ("What's the opposite of 'generous'?", "Stingy.")]
    qa_zh = [(f"{a}加{b}等于多少？", f"{a + b}。"), (f"{a}乘{b}是多少？", f"{a * b}。"), (f"{km}公里是多少英里？", f"约{km * 0.621:.1f}英里。"),
             ("澳大利亚的首都是哪？", "堪培拉。"), ("谢谢，没事了", "不客气！"), ("3小时是多少分钟？", "180分钟。"),
             ("早上好！", "早上好！有什么可以帮你？"), (f"{base}的{pct}%是多少？", f"{pct * base / 100:g}。"), ("西红柿是水果吗？", "从植物学上说是水果。"),
             ("闰年有多少天？", "366天。"), ("一斤是多少克？", "500克。"), ("“开心”的近义词是什么？", "快乐。"), ("蓝色加黄色是什么颜色？", "绿色。"),
             ("《红楼梦》作者是谁？", "曹雪芹。"), ("水的沸点是多少摄氏度？", "100°C。"), ("“谢谢”用英语怎么说？", "Thank you."),
             ("一周有几天？", "7天。"), ("“高兴”的反义词是什么？", "难过。")]
    return qa_zh[tpl(len(qa_zh))] if c.lang != "en" else qa_en[tpl(len(qa_en))]


UNSUPPORTED_EN = [("Book me a flight to {c} next week.", "I can't book flights here. I can add a reminder to book it or save the trip dates."),
                  ("Order a pizza for dinner.", "I can't place food orders. Want a reminder to order, or dinner on your calendar?"),
                  ("Call an Uber to the airport.", "I can't request rides. I can start navigation to the airport instead."),
                  ("Translate my last voice memo.", "I don't have a tool for voice memos, so I can't do that here."),
                  ("Buy two movie tickets for tonight.", "I can't buy tickets. I can set a reminder or add the movie to your calendar."),
                  ("Renew my car insurance online.", "I can't do online purchases or renewals from here.")]
UNSUPPORTED_ZH = [("帮我订一张下周去{cz}的机票", "我这里订不了机票。可以帮你设个订票提醒，或者把行程记到日历上。"),
                  ("点个外卖", "我没法下外卖订单。要不要设个提醒或者在日历上记一下？"),
                  ("帮我叫个滴滴去机场", "我叫不了车，不过可以帮你开导航去机场。"),
                  ("买两张今晚的电影票", "我买不了票，可以帮你设提醒或者记到日历。"),
                  ("帮我续一下车险", "我这里没法办理线上续保。")]
HARD = {  # reason -> (en templates, zh templates)
    "long_document": (["Read the 80-page contract at {path} and list every clause about termination and penalties.",
                       "Summarize each chapter of the 300-page PDF {path} and compare it with last year's version.",
                       "Go through all 2,000 emails from this year and build a timeline of the {proj} project with decisions and owners.",
                       "Analyze the 50-page financial report {path} and flag every risk factor with page numbers.",
                       "Compare these three 40-page lease agreements clause by clause and tell me which is best.",
                       "Extract every table from the 120-page annual report {path} and reconcile the totals.",
                       "Review my whole thesis draft {path} (150 pages) and rewrite the weak arguments.",
                       "Read every document in my Work folder and write a 10-page briefing on the {proj} account."],
                      ["把{path}这份80页的合同读完，列出所有关于违约和赔偿的条款", "总结这份300页PDF {path} 每一章，并和去年的版本对比",
                       "把今年2000封邮件过一遍，整理{proj}项目的完整时间线和负责人", "分析这份50页的财报{path}，标出所有风险点和页码",
                       "逐条对比这三份40页的租房合同，告诉我哪份最好", "把我150页的论文{path}全看一遍，重写论证薄弱的部分"]),
    "complex_reasoning": (["Prove that there are infinitely many primes of the form 4k+3.",
                           "Solve this: a 12-city traveling salesman problem with these distances, find the optimal route: {mat}.",
                           "Derive the closed form of the integral of x^3·e^(-x^2)·ln(x) from 0 to infinity, step by step.",
                           "Plan my family's 3-week Europe trip across 9 cities minimizing cost with these 40 constraints.",
                           "Given my 5 years of bank statements, compute my exact tax liability under both filing options and explain which is optimal.",
                           "Find all integer solutions to x^3 + y^3 + z^3 = 42 with |x|,|y|,|z| < 10^17.",
                           "Build a full mortgage-vs-rent model over 30 years with inflation, tax and investment scenarios and tell me which wins.",
                           "Solve this olympiad geometry problem and give a rigorous proof: {geo}"],
                          ["证明存在无穷多个形如4k+3的素数", "求x^3·e^(-x^2)·ln(x)从0到无穷的积分，给出完整推导",
                           "帮我规划三周欧洲九个城市的家庭旅行，满足这40个约束并让总花费最低", "根据我五年的银行流水，精确算出两种报税方式的税额并说明哪种最优",
                           "做一个30年买房还是租房的完整模型，考虑通胀、税和投资收益，告诉我哪个划算", "解这道奥数几何题并给出严格证明：{geo}"]),
    "coding": (["Write a full-stack Next.js app with user auth, Stripe billing and an admin dashboard.",
                "Refactor my 3,000-line Python codebase into a clean package with tests and type hints.",
                "Implement a red-black tree in Rust with insert, delete and property-based tests.",
                "Build me an iOS app that syncs my reminders with Google Calendar.",
                "Write a distributed web crawler in Go with rate limiting, retries and a Postgres backend.",
                "Port this 2,000-line C++ physics engine to WebAssembly and optimize it.",
                "Write a compiler for a small Lisp dialect with garbage collection.",
                "Find and fix the race condition in my multithreaded Java server code base."],
               ["帮我写一个带登录、Stripe付费和后台的完整Next.js网站", "把我3000行的Python项目重构成规范的包，加测试和类型注解",
                "用Rust实现红黑树，包括插入删除和属性测试", "写一个能把提醒事项同步到谷歌日历的iOS应用",
                "用Go写一个分布式爬虫，带限速、重试和Postgres存储", "帮我找出Java多线程服务器代码里的竞态条件并修复"]),
    "fresh_information": (["Who won last night's {league} game?", "What's {stock}'s stock price right now?",
                           "What are today's top headlines about {topic}?", "Did {company} announce earnings today? What were the numbers?",
                           "What's the current exchange rate from USD to JPY?", "Is there a traffic jam on the bridge right now?",
                           "What did the Fed decide at today's meeting?", "Which movies are trending this weekend?"],
                          ["昨晚{league}比赛谁赢了？", "{stock}现在股价多少？", "今天关于{topic}的头条新闻有哪些？", "{company}今天发财报了吗？数字怎么样？",
                           "现在美元兑日元汇率是多少？", "美联储今天开会决定了什么？"]),
}
HARD_SLOTS = {"path": ["/Users/me/Documents/contract_v3.pdf", "/Users/me/Documents/report_2026.pdf", "/Users/me/Documents/thesis.docx"],
              "proj": ["Atlas", "Phoenix", "Orion", "Nova"], "mat": ["[matrix attached]"], "geo": ["triangle ABC with incircle tangent points D, E, F; show AD, BE, CF are concurrent."],
              "league": ["NBA", "Premier League", "MLB", "NFL"], "stock": ["NVIDIA", "Apple", "Tesla", "Alibaba"],
              "topic": ["AI regulation", "the election", "the housing market", "climate policy"], "company": ["Apple", "Microsoft", "Tencent", "Nvidia"]}
ESC_TEXT = {"long_document": ("analyze a long document", "分析长文档"), "complex_reasoning": ("hard multi-step reasoning", "复杂推理"),
            "coding": ("a substantial coding task", "大型编程任务"), "fresh_information": ("up-to-date information", "最新信息"),
            "no_local_tool": ("a capability no local tool covers", "本地没有对应工具")}


def gen_no_tool(c, tpl):
    """No matching tool and no escalation tool: answer easy things, decline unsupported ones."""
    if c.rng.random() < 0.5:
        lst = UNSUPPORTED_ZH if c.lang != "en" else UNSUPPORTED_EN
        u, a = lst[tpl(len(lst))]
        cp = c.rng.choice(CITIES); u = u.format(c=cp[0], cz=cp[1])
    else:
        u, a = easy_qa(c, tpl)
    tools = pick_tools(c, [], c.rng.randrange(3, 8))
    return "no_tool", tools, [msg("system", c.system()), msg("user", u)], msg("assistant", a), {"type": "no_call"}


def gen_escalate(c, tpl):
    reason = c.rng.choice(ESC_REASONS + ["no_local_tool"] * 0)
    if reason == "no_local_tool":
        lst = UNSUPPORTED_ZH if c.lang != "en" else UNSUPPORTED_EN
        u, _ = lst[tpl(len(lst))]
        cp = c.rng.choice(CITIES); u = u.format(c=cp[0], cz=cp[1])
    else:
        en, zh = HARD[reason]
        u = (zh if c.lang != "en" else en)[tpl(len(zh if c.lang != "en" else en))]
        u = u.format(**{k: c.rng.choice(v) for k, v in HARD_SLOTS.items()})
    tools = pick_tools(c, [], c.rng.randrange(3, 7), esc=True)
    return "escalate", tools, [msg("system", c.system()), msg("user", u)], \
        msg("assistant", "", [call("escalate_to_cloud", reason=reason)]), {"type": "escalate", "reason": reason}


def gen_local_easy(c, tpl):
    u, a = easy_qa(c, tpl)
    tools = pick_tools(c, [], c.rng.randrange(3, 7), esc=True)
    return "local_easy", tools, [msg("system", c.system()), msg("user", u)], msg("assistant", a), {"type": "no_call"}


GENS = {"single": gen_single, "home": gen_home, "personal": gen_personal, "parallel": gen_parallel, "confirm": gen_confirm,
        "confirmed": gen_confirmed, "multistep": gen_multistep, "ask": gen_ask, "no_tool": gen_no_tool, "escalate": gen_escalate,
        "local_easy": gen_local_easy}
TRAIN_W = {"single": 0.2, "home": 0.05, "personal": 0.08, "parallel": 0.15, "confirm": 0.1, "confirmed": 0.07, "multistep": 0.13,
           "ask": 0.05, "no_tool": 0.05, "escalate": 0.06, "local_easy": 0.06}
TEST_QUOTA = {"single": 30, "home": 12, "personal": 18, "parallel": 24, "confirm": 20, "confirmed": 12, "multistep": 16,
              "ask": 12, "no_tool": 10, "escalate": 22, "local_easy": 18}


def _row(cat, tools, hist, final, exp, c, split, rid):
    tags = [c.lang]
    if any(t["function"]["name"] == "escalate_to_cloud" for t in tools):
        tags.append("esc_tool")
    if split == "train":
        return {"source": "local", "category": cat, "lang": c.lang, "tools": tools, "messages": hist + [final]}
    return {"id": rid, "category": cat, "lang": c.lang, "tags": tags, "tools": tools, "messages": hist, "expected": exp}


def generate(n: int, split: str, seed: int):
    """split='train': n rows drawn by TRAIN_W from the train templates. split='test': TEST_QUOTA items (n ignored)
    from the held-out templates; each multistep scenario yields two test items (first lookup, next action)."""
    rng = random.Random(seed)

    def tpl(k):
        hold = max(1, round(k / 4)) if k >= 4 else 1
        if split == "test":
            return rng.randrange(k - hold, k)
        return rng.randrange(0, max(1, k - hold))

    if split == "train":
        names, weights = zip(*TRAIN_W.items())
        plan = [rng.choices(names, weights)[0] for _ in range(n)]
    else:
        plan = [k for k, v in TEST_QUOTA.items() for _ in range(v)]
    out = []
    for i, g in enumerate(plan):
        c = Ctx(rng)
        if g == "multistep":
            tools, hist, final, exp, first = gen_multistep(c, tpl)
            if split == "train":
                out.append({"source": "local", "category": "multistep", "lang": c.lang, "tools": tools, "messages": hist[:3] + hist[3:] + [final]})
            else:
                tags = [c.lang] + (["esc_tool"] if any(t["function"]["name"] == "escalate_to_cloud" for t in tools) else [])
                out.append({"id": f"la_{i}_a", "category": "multistep_first", "lang": c.lang, "tags": tags, "tools": tools, "messages": hist[:2], "expected": first})
                out.append({"id": f"la_{i}_b", "category": "multistep_next", "lang": c.lang, "tags": tags, "tools": tools, "messages": hist, "expected": exp})
            continue
        cat, tools, hist, final, exp = GENS[g](c, tpl)
        out.append(_row(cat, tools, hist, final, exp, c, split, f"la_{i}"))
    return out
