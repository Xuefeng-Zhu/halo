"""Invented everyday tools, bilingual field labels, and schema constraints."""

import datetime as dt
import math
import re
from copy import deepcopy

VERBS = {
    "search": ("find", "查找"), "list": ("list", "列出"), "get": ("look up", "查询"),
    "book": ("book", "预订"), "quote": ("get a quote for", "询价"),
    "execute": ("run", "运行"), "request": ("request", "申请"),
    "send": ("send", "发送"), "update": ("update", "更新"),
    "reserve": ("reserve", "预留"), "cancel": ("cancel", "取消"),
    "play": ("play", "播放"), "create": ("create", "新建"),
}

# A slash separates required inputs from optional ones for each operation.
DOMAINS = (
    ("garden_plots", "community garden plots", "社区菜地", "search site crops / available", "reserve site date gardener / crops note"),
    ("bike_lockers", "bike lockers", "自行车储物柜", "list site / accessible", "reserve site start duration / accessible", "cancel locker_code / note"),
    ("pottery_kilns", "pottery kiln slots", "陶艺窑炉时段", "search site firing / date", "book site firing date / quantity note"),
    ("study_buddies", "peer tutoring sessions", "同伴辅导课", "search subject weekday / remote", "request subject start student / remote email note"),
    ("pantry_stock", "pantry inventory entries", "食品柜库存记录", "list shelf / tags", "update shelf groceries / note"),
    ("pet_wash", "self-service pet wash bays", "自助宠物清洗间", "search site pet_size / date", "reserve site date time pet / duration note"),
    ("choir_rooms", "choir rehearsal rooms", "合唱排练室", "search site group_size accessible / date", "book site date time duration / group_size accessible note"),
    ("parcel_cubbies", "parcel locker holds", "包裹柜暂存", "get parcel_id / site", "update parcel_id expiry / phone note"),
    ("home_heat", "thermostat schedules", "恒温器定时设置", "list room weekday enabled / time", "update room weekday time temperature / enabled"),
    ("family_albums", "family photo albums", "家庭相册", "search title tags / shared", "create title photos / tags shared note"),
    ("recipe_box", "recipe cards", "食谱卡片", "search ingredients / servings tags", "create title ingredients servings / tags note"),
    ("school_carpool", "school carpool rides", "上学拼车行程", "search route weekday / seats", "request route date rider seats / phone note"),
    ("plant_water", "plant watering schedules", "植物浇水计划", "list room / enabled", "update room weekday volume / enabled note"),
    ("reading_pods", "library study pods", "图书馆自习间", "search site group_size accessible / date", "book site date window / group_size note"),
    ("repair_cafe", "repair café workbench slots", "社区维修台时段", "search site repair_kind available / date", "reserve site start repair_kind / email note"),
    ("sewing_desks", "shared sewing desks", "共享缝纫桌", "list site / available", "book site window / quantity note"),
    ("tool_shed", "neighborhood tool loans", "社区工具借用", "search equipment site / available", "request equipment date borrower / duration phone"),
    ("seed_swap", "seed exchange listings", "种子交换清单", "search crops / site tags", "create crops gardener site / quantity note"),
    ("compost_bins", "compost bin checks", "堆肥箱巡检", "list site weekday / tags", "create site date moisture / note"),
    ("workshop_safety", "workshop cleanup reminders", "工坊清洁提醒", "list site / enabled", "send site message / email"),
    ("trail_notebook", "walking trail notes", "步道笔记", "search route tags / city", "create route title / city note tags"),
    ("laundry_rotas", "shared laundry rotations", "共用洗衣排班", "list site weekday / available", "reserve site start duration / note"),
    ("home_blinds", "smart blind routines", "智能窗帘定时", "get room weekday / time", "update room weekday time percentage / enabled"),
    ("craft_supplies", "craft supply lists", "手工材料清单", "search materials / tags", "create title materials / note tags"),
    ("community_fridge", "community fridge donations", "社区冰箱捐赠记录", "list site expiry / available", "create site groceries expiry / donor note"),
    ("bread_starter", "sourdough feeding reminders", "酵种喂养提醒", "list weekday / enabled", "update weekday time volume / enabled note"),
    ("household_keys", "spare key records", "备用钥匙记录", "get key_hash / site", "create site holder / note"),
    ("storage_crates", "household storage crates", "家用收纳箱", "search shelf tags / room", "update crate_code shelf / tags note"),
    ("pool_lanes", "neighborhood lap lanes", "社区泳池泳道", "list site date / available lanes", "reserve site date time lanes / duration note"),
    ("shoe_repair", "shoe repair estimates", "修鞋估价单", "quote repair_kind quantity / budget city", "get order_id / email"),
    ("rain_barrels", "rain barrel readings", "雨水桶读数", "list site / date", "create site date fill / note"),
    ("desk_lamps", "desk lamp routines", "台灯定时", "get room / weekday", "update room weekday time brightness / enabled"),
    ("boardgame_shelf", "shared board game loans", "共享桌游借用记录", "search title / group_size available", "request title borrower date / email note"),
    ("plant_cuttings", "plant cutting exchanges", "植物插枝交换", "search crops / city", "create crops city grower / quantity note"),
    ("lunch_rotas", "packed lunch plans", "自带午餐计划", "list weekday / tags", "update weekday ingredients servings / note"),
    ("home_inventory", "household inventory lists", "家用物品清单", "search room tags / shelf", "create room title / shelf note tags"),
    ("hallway_bulletin", "building noticeboard posts", "楼栋公告栏帖子", "list site / tags", "create site title message / expiry tags"),
    ("drawing_table", "art room worktables", "画室工作桌", "search site group_size accessible / date", "reserve site date window / accessible note"),
    ("stroller_bays", "stroller parking bays", "婴儿车停放位", "list site date / available", "reserve site date duration / note", "cancel locker_code / site"),
    ("quiet_hours", "household quiet-hour schedules", "家庭安静时段", "list room / weekday", "update room weekday window / enabled note"),
    ("air_filter", "air filter maintenance logs", "空气滤网维护日志", "list room / date", "create room date filter_grade / note"),
    ("garden_sprinklers", "garden sprinkler cycles", "花园喷灌周期", "list site weekday / enabled", "execute site zones duration / volume note"),
    ("home_containers", "meal prep container labels", "备餐盒标签", "search title / expiry", "create title expiry / servings note"),
    ("dog_walk_board", "neighborhood dog walking plans", "邻里遛狗计划", "list route weekday / pet_size", "create route start pet walker / phone note"),
    ("ceramic_glazes", "ceramic glaze swatch notes", "陶瓷釉色样片笔记", "search finish / tags", "create title finish firing / tags note"),
    ("floor_cleaning", "robot floor cleaning schedules", "扫地机器人清洁计划", "list room weekday enabled / time", "execute room zones quiet / duration note"),
    ("freezer_drawers", "freezer drawer inventory", "冷冻柜抽屉库存", "search shelf / expiry", "update shelf groceries / expiry note"),
    ("porch_dropoffs", "porch drop-off instructions", "门廊送达说明", "get site / date", "send site message / window phone note"),
)

FIELDS = {}
FIELD_RULES = {}
VALUES = {}


def _field(key, en, zh, rule, values=None):
    FIELDS[key] = (en, zh)
    FIELD_RULES[key] = {**rule, "description": en}
    if values is not None:
        VALUES[key] = values


def _text(key, en, zh, english, chinese):
    _field(key, en, zh, {"type": "string"}, (english.split("|"), chinese.split("|")))


def _pattern(key, en, zh, pattern, example, values=None):
    _field(key, en, zh, {"type": "string", "pattern": pattern}, values)
    FIELD_RULES[key]["description"] += f" (format: {example})."


def _enum(key, en, zh, choices):
    items = choices.split("|")
    _field(key, en, zh, {"type": "string", "enum": items})
    FIELD_RULES[key]["description"] += " (one of " + ", ".join(items) + ")."


def _number(key, en, zh, low, high, kind="integer"):
    _field(key, en, zh, {"type": kind, "minimum": low, "maximum": high})
    FIELD_RULES[key]["description"] += f" ({low} to {high}, inclusive)."


def _array(key, en, zh, item, low=1, high=3):
    _field(key, en, zh, {"type": "array", "items": FIELD_RULES[item], "minItems": low, "maxItems": high})
    FIELD_RULES[key]["description"] += f" ({low}–{high} entries)."


def _object(key, en, zh, *fields):
    _field(key, en, zh, {"type": "object", "properties": {name: FIELD_RULES[name] for name in fields},
                        "required": list(fields), "additionalProperties": False})


_people = ("Maya Chen|Hannah Patel|Eli Park|Nora Brooks|Sam Rivera|Amira Stone",
           "林小满|周宁|陈思远|王雨晴|何嘉怡|赵向阳")
for _key, _en, _zh in (
    ("gardener", "gardener’s name", "种植人姓名"), ("student", "student’s name", "学生姓名"),
    ("rider", "rider’s name", "乘车人姓名"), ("borrower", "borrower’s name", "借用人姓名"),
    ("donor", "donor’s name", "捐赠人姓名"), ("holder", "key holder’s name", "钥匙保管人姓名"),
    ("grower", "grower’s name", "育苗人姓名"), ("walker", "dog walker’s name", "遛狗人姓名"),
):
    _text(_key, _en, _zh, *_people)

_text("site", "site name", "场地名称", "Oak Court|Maple Commons|Cedar Row|Juniper House|North Annex|Riverside Hub",
      "梧桐里|南桥社区|春和苑|青竹园|河畔活动站|北区活动中心")
_text("city", "city", "城市", "Portland|Madison|Halifax|Bristol|Calgary", "成都|苏州|青岛|昆明|杭州")
_text("room", "room name", "房间名称", "sunroom|kitchen|guest bedroom|upstairs study|mudroom", "阳台|厨房|客卧|楼上书房|玄关")
_text("shelf", "shelf label", "架子标签", "top shelf|wire rack|left drawer|bottom bin", "顶层架|铁丝架|左抽屉|底层收纳盒")
_text("title", "title", "标题", "Sunday favorites|Rainy day collection|Spring cleanup|August at home|Weekend project",
      "周末收藏|雨天清单|春季整理|八月居家|周末小项目")
_text("pet", "pet’s name", "宠物名字", "Mochi|Biscuit|Pepper|Tilly|Noodle", "团子|豆包|皮皮|花卷|芝麻")
_text("subject", "subject", "辅导科目", "fractions|essay writing|geometry|reading comprehension", "分数运算|作文|几何|阅读理解")
_text("route", "route name", "路线名称", "Creek Loop|Elm Street Loop|North Gate route|Riverside path", "小溪环线|榆树街环线|北门路线|滨河步道")
_text("message", "message text", "留言内容", "Please leave the gate latched|Use the side entrance|The shelves have been wiped down",
      "请把院门扣好|请走侧门|架子已经擦干净了")
_text("note", "note", "备注", "I’ll bring my own gloves|Please use the side door|I can pick it up after work|Leave a little room on the left",
      "我会自带手套|麻烦走侧门|我下班后过来取|左边请留一点空间")
_text("tag", "organizing tag", "分类标签", "weekend|spring|family|upstairs|supplies|to review", "周末|春季|家庭|楼上|物资|待核对")
_text("ingredient", "ingredient name", "食材名称", "rolled oats|brown rice|lemons|carrots|chickpeas|green onions", "燕麦片|糙米|柠檬|胡萝卜|鹰嘴豆|小葱")
_text("material", "craft material", "手工材料", "linen thread|scrap cotton|felt sheets|cardstock", "亚麻线|碎棉布|毛毡片|卡纸")
_text("crop", "plant or seed variety", "植物或种子品种", "snap peas|Thai basil|cherry tomatoes|rainbow chard", "荷兰豆|九层塔|樱桃番茄|彩虹甜菜")
_text("equipment", "tool name", "工具名称", "socket wrench|step ladder|hedge shears|hand plane", "套筒扳手|折叠梯|修枝剪|手刨")
_text("caption", "photo caption", "照片说明", "First snow|Back porch breakfast|The new puppy|Saturday garden", "初雪|门廊早餐|新来的小狗|周六的花园")

_date = r"[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])"
_time = r"([01][0-9]|2[0-3]):[0-5][0-9]"
_pattern("date", "date", "日期", f"^{_date}$", "YYYY-MM-DD")
_pattern("expiry", "expiry date", "到期日期", f"^{_date}$", "YYYY-MM-DD")
_pattern("time", "start time", "开始时间", f"^{_time}$", "24-hour HH:MM")
_pattern("end_time", "end time", "结束时间", f"^{_time}$", "24-hour HH:MM")
_pattern("start", "start date and time", "开始日期和时间", f"^{_date}T{_time}$", "local YYYY-MM-DDTHH:MM")
_pattern("email", "contact email", "联系邮箱", r"^[^@\s]+@[^@\s]+\.[^@\s]+$", "name@example.com",
         (("maya@example.com", "eli@example.com", "nora@example.com"), ("lin@example.com", "zhou@example.com", "chen@example.com")))
_pattern("phone", "callback number", "联系电话", r"^\+1-[0-9]{3}-[0-9]{3}-[0-9]{4}$", "+1-202-555-0100")
_pattern("order_id", "repair order number", "维修单号", r"^ORD-[0-9]{5}$", "ORD-12345")
_pattern("parcel_id", "parcel reference", "包裹编号", r"^[0-9]{8}$", "eight digits")
_pattern("locker_code", "reservation code", "预留编号", r"^[A-Z]{2}[0-9]{2}-[A-Z]{2}$", "AB12-XY")
_pattern("crate_code", "crate label", "收纳箱编号", r"^[A-Z]{2}[0-9]{2}-[A-Z]{2}$", "AB12-XY")
_pattern("key_hash", "key record code", "钥匙记录码", r"^[0-9a-f]{6}$", "six lowercase hexadecimal characters")
_pattern("filename", "photo filename", "照片文件名", r"^IMG_[0-9]{4}\.jpg$", "IMG_1234.jpg")

_enum("weekday", "day of the week", "星期", "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday")
_enum("firing", "kiln firing program", "烧制程序", "bisque|cone 5 glaze|cone 6 glaze|low-fire glaze")
_enum("pet_size", "pet size", "宠物体型", "small|medium|large|小型|中型|大型")
_enum("repair_kind", "repair type", "维修类型", "small patch|seam repair|hardware replacement|general inspection")
_enum("finish", "glaze finish", "釉面效果", "matte|satin|gloss|speckled")
_enum("filter_grade", "filter grade", "滤网等级", "MERV 8|MERV 11|MERV 13")
_enum("currency", "currency code", "币种代码", "USD|CAD|GBP|CNY")
_enum("zone", "zone name", "区域名称", "entrance|south side|north side|center|入口|南侧|北侧|中央")

_number("duration", "duration in minutes", "时长（分钟）", 15, 180)
_number("quantity", "number of items", "物品数量", 1, 12)
_number("group_size", "group size", "人数", 1, 24)
_number("servings", "number of servings", "份数", 1, 10)
_number("seats", "number of seats", "座位数", 1, 5)
_number("lane", "lane number", "泳道号", 1, 8)
_number("temperature", "temperature in degrees Celsius", "温度（摄氏度）", 15, 28, "number")
_number("amount", "amount in the selected currency", "金额", 1, 250, "number")
_number("volume", "water volume in milliliters", "用水量（毫升）", 25, 2000)
for _key, _en, _zh in (
    ("percentage", "blind opening percentage", "窗帘开启百分比"), ("fill", "fill percentage", "装满百分比"),
    ("moisture", "moisture percentage", "湿度百分比"), ("brightness", "brightness percentage", "亮度百分比"),
):
    _number(_key, _en, _zh, 0, 100)

for _key, _en, _zh in (
    ("available", "whether to show available slots only", "是否只显示空位"),
    ("accessible", "whether step-free access is needed", "是否需要无障碍通道"),
    ("remote", "whether to meet online", "是否线上见面"), ("shared", "whether to share with family", "是否与家人共享"),
    ("enabled", "whether the schedule is on", "是否启用定时"), ("quiet", "whether to clean in quiet mode", "是否用静音模式清扫"),
):
    _field(_key, _en, _zh, {"type": "boolean"})

_object("window", "time window with start and end times", "起止时间段", "time", "end_time")
_object("price", "price with amount and currency", "含金额和币种的价格", "amount", "currency")
_object("budget", "budget with a maximum price", "含最高限价的预算", "price")
_object("grocery", "grocery line with ingredient and quantity", "含食材和数量的清单项", "ingredient", "quantity")
_object("photo", "photo with a filename and caption", "含文件名和说明的照片", "filename", "caption")
_array("tags", "organizing tags", "分类标签", "tag")
_array("ingredients", "ingredient list", "食材清单", "ingredient")
_array("materials", "materials list", "材料清单", "material")
_array("crops", "plant varieties", "植物品种", "crop")
_array("lanes", "lane numbers", "泳道号列表", "lane")
_array("zones", "zones to cover", "要处理的区域", "zone")
_array("groceries", "grocery lines", "食材明细", "grocery")
_array("photos", "photos with captions", "带说明的照片列表", "photo")

QUOTED_NOTES = (
    ('Leave it by the "Staff only" door', "I can pick it up after the children's club", 'Mark it "for Saturday"'),
    ('请放在写着"值班室"的门边', '请标记为"周六用"', '请留在"自取"架上'),
)
ID_FIELDS = frozenset(("order_id", "parcel_id", "locker_code", "crate_code", "key_hash", "filename"))


def _name(domain, operation, style):
    camel = "".join(word.title() for word in domain.split("_"))
    return (
        f"{camel}_{operation.title()}", f"{operation}_{domain}", f"{domain.replace('_', '.')}.{operation}",
        f"{operation}{camel}",
    )[style]


def build_library():
    tools = []
    for index, (domain, en, zh, *operations) in enumerate(DOMAINS):
        for offset, definition in enumerate(operations):
            operation, fields = definition.split(" ", 1)
            required, optional = (part.split() for part in fields.split("/"))
            tools.append({
                "domain": domain, "labels": [en, zh], "operation": operation,
                "function": {
                    "name": _name(domain, operation, (index + offset) % 4),
                    "description": f"{VERBS[operation][0].capitalize()} {en}.",
                    "parameters": {
                        "type": "object",
                        "properties": {key: deepcopy(FIELD_RULES[key]) for key in required + optional},
                        "required": required, "additionalProperties": False,
                    },
                },
            })
    return tools


def sample_value(rng, field, lang):
    schema = FIELD_RULES[field]
    kind = schema["type"]
    if field in VALUES:
        return rng.choice(VALUES[field][lang != "en"])
    if "enum" in schema:
        choices = schema["enum"]
        if field in {"pet_size", "zone"}:
            middle = len(choices) // 2
            choices = choices[:middle] if lang == "en" else choices[middle:]
        return rng.choice(choices)
    if kind == "boolean":
        return rng.choice((True, False))
    if kind == "object":
        if field == "window":
            hour = rng.randrange(7, 20)
            return {"time": f"{hour:02d}:00", "end_time": f"{hour + 1:02d}:00"}
        return {key: sample_value(rng, key, lang) for key in schema["required"]}
    if kind == "array":
        item = next(key for key, rule in FIELD_RULES.items() if rule is schema["items"])
        count = rng.randint(schema["minItems"], schema["maxItems"])
        values = []
        while len(values) < count:
            value = sample_value(rng, item, lang)
            if value not in values:
                values.append(value)
        return values
    if kind in {"integer", "number"}:
        low, high = schema["minimum"], schema["maximum"]
        if field in {"duration", "volume"}:
            return rng.randrange(low, high + 1, low)
        return rng.randint(low, high) if kind == "integer" else round(rng.uniform(low, high), 2)
    if field in {"date", "expiry", "start"}:
        date = dt.date(2026, 12, 14) + dt.timedelta(days=rng.randrange(120))
        return f"{date}T{sample_value(rng, 'time', lang)}" if field == "start" else date.isoformat()
    if field in {"time", "end_time"}:
        return f"{rng.randrange(7, 21):02d}:{rng.choice(('00', '15', '30', '45'))}"
    if field in {"locker_code", "crate_code"}:
        return f"{rng.choice(('AB', 'CK', 'NW'))}{rng.randrange(10, 100)}-{rng.choice(('XY', 'BR', 'CT'))}"
    return {
        "order_id": lambda: f"ORD-{rng.randrange(10000, 100000)}",
        "parcel_id": lambda: f"{rng.randrange(10**7, 10**8)}",
        "key_hash": lambda: f"{rng.randrange(16**6):06x}",
        "phone": lambda: f"+1-202-555-01{rng.randrange(100):02d}",
        "filename": lambda: f"IMG_{rng.randrange(1000, 10000)}.jpg",
    }[field]()


def constraint_kind(schema):
    if "pattern" in schema:
        return "pattern"
    if "enum" in schema:
        return "enum"
    if "maximum" in schema:
        return "range"
    if schema["type"] in {"array", "object"}:
        return "other"
    if schema["type"] == "boolean":
        return "type"
    return None


def invalid_value(field, original, lang):
    schema = FIELD_RULES[field]
    category = constraint_kind(schema)
    if category == "pattern":
        if field in {"date", "expiry", "start"}:
            return original[:5] + "19" + original[7:]
        if field in {"time", "end_time"}:
            return "28" + original[2:]
        if field == "email":
            return original.replace("@", " at ")
        if field == "phone":
            return original[:-1]
        if field == "filename":
            return original.removesuffix(".jpg") + ".pdf"
        return original[:-1] if field != "order_id" else original.removeprefix("ORD-")
    if category == "enum":
        return "其他" if lang != "en" else "other"
    if category == "range":
        return schema["maximum"] + 1
    if category == "type":
        return "随意" if lang != "en" else "maybe"
    if schema["type"] == "array":
        return []
    return {key: value for key, value in original.items() if key != schema["required"][-1]}


def validate_value(value, schema):
    """Raise ValueError for a value that violates one of the library's schema constraints."""
    types = {"string": (str,), "integer": (int,), "number": (int, float),
             "boolean": (bool,), "array": (list,), "object": (dict,)}
    kind = schema["type"]
    if type(value) not in types[kind] or (type(value) is float and not math.isfinite(value)):
        raise ValueError("schema_type")
    if "enum" in schema and value not in schema["enum"]:
        raise ValueError("schema_enum")
    if kind == "string":
        if len(value) < schema.get("minLength", 0):
            raise ValueError("schema_length")
        if "pattern" in schema and not re.fullmatch(schema["pattern"], value):
            raise ValueError("schema_pattern")
    elif kind in {"integer", "number"}:
        if not schema.get("minimum", -math.inf) <= value <= schema.get("maximum", math.inf):
            raise ValueError("schema_range")
    elif kind == "array":
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", math.inf):
            raise ValueError("schema_size")
        for item in value:
            validate_value(item, schema["items"])
    elif kind == "object":
        if set(schema.get("required", ())) - value.keys():
            raise ValueError("schema_missing")
        properties = schema["properties"]
        if value.keys() - properties.keys():
            raise ValueError("schema_unknown")
        for field, item in value.items():
            validate_value(item, properties[field])


# API names differ from the labels used in the saved profile.
PROFILE_FIELDS = (
    "customerName", "accountHandle", "contactEmail", "callbackNumber", "homeCity",
    "streetAddress", "preferredLanguage", "userTimeZone", "birthDate", "billingCurrency",
    "paymentPreference", "dietaryPreference", "categoryPreferences", "notificationChannel",
    "membershipTier",
)
_text("customerName", "full name", "姓名", "Zella Merewick|Orin Valegrove|Tessa Finchmere",
      "岑听禾|林砚舟|邵栖桐")
_text("accountHandle", "username", "用户名", "reed_lantern|moss_wren|sable_fern", "青苔灯|枫叶舟|松果屏")
_text("contactEmail", "email address", "邮箱", "zella@example.test|orin@example.test|tessa@example.test",
      "tinghe@example.test|yanzhou@example.test|qitong@example.test")
_text("callbackNumber", "phone number", "电话", "+1-202-555-0103|+1-202-555-0164|+1-202-555-0192",
      "+1-202-555-0113|+1-202-555-0154|+1-202-555-0182")
_text("homeCity", "home city", "常住城市", "Bracken Quay|Linden Hollow|Fernwick", "青萤市|竹汀市|石榴港")
_text("streetAddress", "home address", "住址", "7 Larkspur Walk|12 Fern Lane|28 Briar Court",
      "银杏巷7号|青岚街12号|竹影路28号")
_text("preferredLanguage", "preferred language", "常用语言", "Polish|English|French", "简体中文|粤语|英语")
_text("userTimeZone", "time zone", "时区", "Europe/Warsaw|America/Phoenix|Africa/Dakar",
      "Asia/Shanghai|Asia/Taipei|Asia/Singapore")
_text("birthDate", "birthday", "生日", "1994-03-19|1988-09-25|1997-11-03",
      "1992-08-21|1998-02-17|1995-04-11")
_text("billingCurrency", "preferred currency", "首选货币", "CAD|EUR|NZD", "CNY|HKD|SGD")
_text("paymentPreference", "payment method", "付款方式", "bank transfer|debit card|voucher", "银行转账|借记卡|代金券")
_text("dietaryPreference", "dietary preference", "饮食偏好", "vegetarian|dairy-free|low sodium", "素食|无乳制品|低盐")
_text("categoryItem", "category", "类别", "ceramics|ink drawing|birding|weaving", "陶艺|水墨画|观鸟|编织")
_array("categoryPreferences", "preferred categories", "偏好类别", "categoryItem", low=2, high=3)
_text("notificationChannel", "notification channel", "通知渠道", "app inbox|SMS|postal mail", "应用内消息|短信|纸质信件")
_text("membershipTier", "membership tier", "会员等级", "Cedar|Rowan|Willow", "雪松级|花楸级|柳树级")
PROFILE_INTENTS = (
    ("studioPass", "ceramics studio pass", "陶艺工作室通行证", "studioSession", "session", "场次",
     ("Glaze Lab", "Wheel Basics", "Kiln Tour"), ("釉色实验课", "拉坯入门课", "窑炉参观")),
    ("orchardBox", "orchard tasting box", "果园试吃盒", "boxEdition", "box edition", "礼盒款式",
     ("Hill Harvest", "Dusk Pears", "Winter Russets"), ("山坡果篮", "暮色梨选", "冬日褐苹果")),
    ("libraryKit", "library craft kit", "图书馆手工套件", "kitTheme", "kit theme", "套件主题",
     ("Paper Aquarium", "Felt Stars", "Leaf Prints"), ("纸片水族馆", "毛毡星星", "树叶拓印")),
    ("observatoryVisit", "observatory visit", "天文台参观", "visitSlot", "visit slot", "参观时段",
     ("Comet Evening", "Lunar Morning", "Solar Noon"), ("彗星夜场", "观月早场", "太阳午场")),
)
for _, _, _, key, en, zh, english, chinese in PROFILE_INTENTS:
    _field(key, en, zh, {"type": "string"}, (english, chinese))


def profile_tool(intent, backed, required):
    name, en, zh, request_field, *_ = intent
    return {
        "domain": name, "operation": "book", "labels": (en, zh),
        "function": {
            "name": "reserve" + name[0].upper() + name[1:],
            "description": f"Reserve a {en} for the customer.",
            "parameters": {
                "type": "object", "properties": {key: FIELD_RULES[key] for key in (request_field, *backed)},
                "required": [*required], "additionalProperties": False,
            },
        },
    }
