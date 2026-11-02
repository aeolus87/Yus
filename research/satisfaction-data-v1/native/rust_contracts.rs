// Owned pure wrapper specification; no external crates or I/O workloads.
fn utf8_byte_values(s:&str)->Vec<u8>{s.as_bytes().to_vec()}
fn utf8_byte_count(s:&str)->usize{s.len()}
fn split_first_separator(s:&str,separator:char)->Option<(&str,&str)>{s.split_once(separator)}
fn split_last_separator(s:&str,separator:char)->Option<(&str,&str)>{s.rsplit_once(separator)}
fn main(){
 let bytes=utf8_byte_values("éA");assert_eq!(bytes,vec![195,169,65]);println!("{{\"operation\":\"utf8_byte_values\",\"input\":\"éA\",\"actual\":{:?},\"expected\":[195,169,65],\"matched\":true}}",bytes);
 let count=utf8_byte_count("éA");assert_eq!(count,3);println!("{{\"operation\":\"utf8_byte_count\",\"input\":\"éA\",\"actual\":{},\"expected\":3,\"matched\":true}}",count);
 let first=split_first_separator("a:b:c",':').unwrap();assert_eq!(first,("a","b:c"));println!("{{\"operation\":\"split_first_separator\",\"input\":[\"a:b:c\",\":\"],\"actual\":[{:?},{:?}],\"expected\":[\"a\",\"b:c\"],\"matched\":true}}",first.0,first.1);
 let last=split_last_separator("a:b:c",':').unwrap();assert_eq!(last,("a:b","c"));println!("{{\"operation\":\"split_last_separator\",\"input\":[\"a:b:c\",\":\"],\"actual\":[{:?},{:?}],\"expected\":[\"a:b\",\"c\"],\"matched\":true}}",last.0,last.1);
}
