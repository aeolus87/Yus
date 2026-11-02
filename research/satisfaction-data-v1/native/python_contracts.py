"""Owned pure wrapper specification; this is not the whole upstream API surface."""
import json
import re
from urllib.parse import quote, quote_plus


def ascii_text(value):
    if type(value) is not str or not value.isascii():raise ValueError('ASCII text required')
    return value

def encode_url_path_ascii(value):return quote(ascii_text(value),safe='/')
def encode_form_component_ascii(value):return quote_plus(ascii_text(value),safe='')
def serialize_json_compact(value):return json.dumps(value,ensure_ascii=True,allow_nan=False,separators=(',',':'))
def parse_json_value(value):return json.loads(value)
def first_digit_text(value):
    ascii_text(value);m=re.search(r'[0-9]+',value)
    return m.group(0) if m else None

def first_digit_position(value):
    ascii_text(value);m=re.search(r'[0-9]+',value)
    return m.start() if m else -1

def sort_numbers_ascending(value):
    if type(value)is not list or any(type(x)is not int for x in value):raise ValueError('List of integers required')
    return sorted(value)

def sort_numbers_descending(value):
    if type(value)is not list or any(type(x)is not int for x in value):raise ValueError('List of integers required')
    return sorted(value,reverse=True)

if __name__=='__main__':
    fixtures=[('encode_url_path_ascii','a b/c','a%20b/c'),('encode_form_component_ascii','a b/c','a+b%2Fc'),
      ('serialize_json_compact',{'b':[1,2],'a':True},'{"b":[1,2],"a":true}'),('parse_json_value','{"answer":7}',{'answer':7}),
      ('first_digit_text','ab007cd42','007'),('first_digit_position','ab007cd42',2),
      ('sort_numbers_ascending',[4,1,4,-2],[-2,1,4,4]),('sort_numbers_descending',[4,1,4,-2],[4,4,1,-2])]
    for operation,value,expected in fixtures:
        actual=globals()[operation](value);assert actual==expected and type(actual)is type(expected),(operation,actual,expected)
        print(json.dumps({'operation':operation,'input':value,'expected':expected,'actual':actual,'matched':True},ensure_ascii=True))
